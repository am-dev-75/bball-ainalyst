"""End to end on the synthetic game, through the real SDKs and HTTP."""
import math

import pytest
import synthetic as syn
from fake_servers import serve

from bball_ainalyst import analysis, pipeline, video
from bball_ainalyst.providers import ProviderConfig, create_provider
from bball_ainalyst.providers.session import InferenceSession

SETTINGS = {"sample_fps": 2.0, "frames_per_request": 6, "image_edge": 1280}


@pytest.fixture(scope="session")
def clips(tmp_path_factory):
    d, out = tmp_path_factory.mktemp("clips"), {}
    for pan in (False, True):
        syn.render(d / f"{pan}.avi.mp4", pan)
        video.make_proxy(d / f"{pan}.avi.mp4", d / f"proxy{pan}.mp4")
        out[pan] = d / f"proxy{pan}.mp4"
    return out


def run(clip, tmp_path, kind, pan=False, coords="pixel", noise=0.0, **server):
    oracle = syn.Oracle(pan, coords, noise)
    s, url = serve(oracle, **server)
    base = url if kind == "anthropic" else url + "/v1"
    provider = create_provider(ProviderConfig("x", kind, "Fake", "fake-model", base, "test", coords))
    session = InferenceSession(provider, tmp_path / "cache", (1, 1))
    raw = pipeline.Pipeline(clip, session, SETTINGS, 0, syn.SECONDS * syn.FPS, {}).run()
    pipeline.save_raw(raw, tmp_path)
    s.shutdown()
    return raw, analysis.build(pipeline.load_raw(tmp_path), {}), session, s


def walked(pid):
    """Ground covered, ignoring drifts under 0.2 m/s as the app does."""
    legs = zip(syn.PATHS[pid], syn.PATHS[pid][1:])
    return sum(d for a, b in legs if (d := math.dist(a[1:], b[1:])) / (b[0] - a[0]) > 0.2)


def check(result, position=0.2, distance=0.15):
    assert result["calibration"]["ok"] and result["calibration"]["quality"] == "good"
    players = {p["id"]: p for p in result["players"]}
    assert set(players) == set(syn.PATHS)
    for pid, p in players.items():
        errors = [math.dist(c, syn.where(pid, n / syn.FPS)) for n, c in zip(p["frames"], p["court"]) if c]
        assert len(errors) > 0.8 * syn.SECONDS * syn.FPS
        assert sorted(errors)[len(errors) // 2] < position, (pid, sorted(errors)[len(errors) // 2])
        assert p["stats"]["distance_m"] == pytest.approx(walked(pid), rel=distance, abs=1)
    shots = result["shots"]
    assert [(s["player"], s["result"]) for s in shots] == [(p, r) for _, p, _, r in syn.SHOTS]
    assert [s["value"] for s in shots] == [3, 2, 2]
    for s, (t, pid, angle, _) in zip(shots, syn.SHOTS):
        assert s["time"] == pytest.approx(t, abs=0.3)
        assert math.dist(s["court"], syn.where(pid, t)) < 0.35
    p2 = players["P2"]["stats"]
    assert p2["points"] == 5 and p2["fg"] == {"made": 2, "attempts": 2, "pct": 100.0}
    assert p2["turnovers"] == 1 and players["P1"]["stats"]["passes"] == 2
    assert players["P1"]["stats"]["assists"] == 1 and players["P1"]["stats"]["rebounds"] == 1
    assert players["P3"]["stats"]["fg"]["attempts"] == 1 and players["P4"]["stats"]["points"] == 0
    return shots


@pytest.mark.parametrize("kind,opts", [
    ("anthropic", {}), ("anthropic", {"no_effort": True}), ("openai", {}), ("openai_compatible", {}),
    ("openai_compatible", {"no_schema": True, "coords": "norm1000"})])
def test_fixed_camera(clips, tmp_path, kind, opts):
    raw, result, session, server = run(clips[False], tmp_path, kind, **opts)
    assert raw.cam.static
    shots = check(result)
    measured = [(s, a) for s, (_, _, a, _) in zip(shots, syn.SHOTS) if s["arc"]]
    assert len(measured) >= 2
    for s, angle in measured:
        assert s["arc"]["release_angle"] == pytest.approx(angle, abs=4)
        assert s["arc"]["release_height"] == pytest.approx(syn.RELEASE_Z, abs=0.3)
    # local rim reading agrees with the truth without any model
    assert not any(s["disputed"] for s in shots)
    used = session.summary()
    assert used["calls"] == len(server.oracle.requests) and used["cost_usd"] > 0


def test_moving_camera(clips, tmp_path):
    raw, result, _, _ = run(clips[True], tmp_path, "openai", pan=True)
    assert not raw.cam.static
    check(result)


def test_imprecise_boxes(clips, tmp_path):
    """Boxes off by several pixels, as real models return them."""
    _, result, _, _ = run(clips[False], tmp_path, "anthropic", noise=5.0)
    check(result, position=0.35, distance=0.35)


def test_rerun_is_free_and_edits_are_local(clips, tmp_path):
    raw, result, first, _ = run(clips[False], tmp_path, "anthropic")
    cache = InferenceSession(first.provider, tmp_path / "cache", (1, 1))
    pipeline.Pipeline(clips[False], cache, SETTINGS, 0, syn.SECONDS * syn.FPS, {}).run()  # server is down
    assert cache.calls == 0 and cache.cached == first.calls

    key = result["shots"][0]["key"]
    edited = analysis.build(raw, {"shots": {key: {"result": "missed"}}, "players": {"P2": {"name": "Ann", "merge_into": ""},
                                                                                   "P4": {"hidden": True}}})
    stats = {p["id"]: p for p in edited["players"]}
    assert stats["P2"]["stats"]["points"] == 2 and stats["P2"]["name"] == "Ann" and "P4" not in stats
    moved = analysis.build(raw, {"shots": {key: {"player": "P1"}}, "players": {"P3": {"merge_into": "P1"}}})
    assert {p["id"]: p["stats"]["points"] for p in moved["players"]}["P1"] == 3
    blank = analysis.build(raw, {"calibration": {"points": [], "rims": []}})
    assert not blank["calibration"]["ok"] and blank["players"][0]["stats"]["distance_m"] is None and blank["shots"] == []
