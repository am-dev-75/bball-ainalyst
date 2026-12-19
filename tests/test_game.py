# Copyright 2026 Andrea Marson
# SPDX-License-Identifier: Apache-2.0
"""End to end on the synthetic game, through the real SDKs and HTTP."""
import math
import re

import pytest
import synthetic as syn
from fake_servers import serve

from bball_ainalyst import analysis, checkpoints, motion, pipeline, video
from bball_ainalyst.providers import ProviderConfig, create_provider
from bball_ainalyst.providers.session import Cancelled, InferenceSession, Unreachable

SETTINGS = {"sample_fps": 2.0, "frames_per_request": 6, "image_edge": 1280}


@pytest.fixture(scope="session")
def clips(tmp_path_factory):
    d, out = tmp_path_factory.mktemp("clips"), {}
    for pan in (False, True):
        syn.render(d / f"{pan}.avi.mp4", pan)
        video.make_proxy(d / f"{pan}.avi.mp4", d / f"proxy{pan}.mp4")
        out[pan] = d / f"proxy{pan}.mp4"
    return out


def run(clip, tmp_path, kind, pan=False, coords="pixel", noise=0.0, oracle=None, tune=None, **server):
    oracle = oracle or syn.Oracle(pan, coords, noise)
    s, url = serve(oracle, **server)
    base = url if kind == "anthropic" else url + "/v1"
    provider = create_provider(ProviderConfig("x", kind, "Fake", "fake-model", base, "test", coords))
    session = InferenceSession(provider, tmp_path / "cache", (1, 1))
    session.retry_waits = (0, 0)
    if tune:
        tune(session)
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
    teams = result["team_stats"]
    for t, figures in teams.items():
        mine = [p["stats"] for p in players.values() if p["team"] == t]
        assert figures["points"] == sum(m["points"] for m in mine) and figures["players"] == len(mine)
        assert figures["fg"]["attempts"] == sum(m["fg"]["attempts"] for m in mine)
        assert figures["assists"] == sum(m["assists"] for m in mine)
    assert sum(f["points"] for f in teams.values()) == sum(s["points"] for s in shots)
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
    assert "rim" not in server.oracle.requests  # the rim agreed with the ball: no close-up was paid for
    assert result["calibration"]["problems"] == [] and result["calibration"]["rim_doubt"] is None



def test_cut_off_replies_are_split(clips, tmp_path):
    """A model that can describe at most 2 frames at a time still gets every frame done."""
    raw, result, session, server = run(clips[False], tmp_path, "openai_compatible", cut_over=2)
    assert server.cuts > 0 and all(raw.dets.get(k) is not None for k in raw.keyframes)
    check(result)
    tracks = [s for s in server.oracle.requests if s == "track"]
    assert len(tracks) > len(raw.keyframes) / 6 + server.cuts - 1  # the halves were asked for, not the same request again

def test_broken_off_replies_are_asked_again_then_split(clips, tmp_path):
    """A host that keeps failing half way on groups of more than 3 frames."""
    raw, result, session, server = run(clips[False], tmp_path, "openai_compatible", break_over=3)
    groups = -(-len(raw.keyframes) // 6)
    assert server.breaks == 3 * groups  # each group of 6 asked three times, then split into halves that work
    check(result)



def times(labels):
    return [float(re.search(r"t=([\d.]+)s", s)[1]) for s in labels]


def test_parts_the_model_keeps_failing_are_left_out(clips, tmp_path):
    """Frames around 13 s and the first shot always fail: the rest is analysed and the gaps are named."""
    def fail(stage, labels):
        t = times(labels)
        return (stage == "track" and any(12.9 < x < 13.1 for x in t)) or (stage == "shot" and min(t) < 8)

    raw, result, _, server = run(clips[False], tmp_path, "openai_compatible", fail=fail)
    gaps = {g["stage"]: g for g in result["gaps"]}
    assert set(gaps) == {"players", "shot"} and gaps["players"]["from"] <= 13 <= gaps["players"]["to"]
    assert "broke off" in gaps["players"]["error"]
    assert 13 * syn.FPS not in raw.keyframes and len(raw.keyframes) > 40  # left out, not shown as an empty court
    shots = result["shots"]
    assert [s["result"] for s in shots] == ["made", "missed", "made"]  # the first from the ball's path alone
    assert [s["unchecked"] for s in shots] == [True, False, False]
    assert {p["id"] for p in result["players"]} == set(syn.PATHS)


def test_too_many_failures_in_a_row_stop_the_run(clips, tmp_path):
    with pytest.raises(pipeline.ProviderError, match="in a row"):
        run(clips[False], tmp_path, "openai_compatible", fail=lambda stage, labels: stage == "track")


def test_a_stopped_run_resumes_without_redoing_local_work(clips, tmp_path, monkeypatch):
    oracle = syn.Oracle()
    server, url = serve(oracle)
    provider = create_provider(ProviderConfig("x", "openai", "Fake", "fake-model", url + "/v1", "test", "pixel"))
    pieces = checkpoints.Checkpoints(tmp_path / "project", 0, syn.SECONDS * syn.FPS)
    pieces.begin()

    def stop_at_players(stage, f):
        if stage == "Finding players and ball":
            raise Cancelled

    session = InferenceSession(provider, tmp_path / "cache", (1, 1))
    with pytest.raises(Cancelled):
        pipeline.Pipeline(clips[False], session, SETTINGS, 0, syn.SECONDS * syn.FPS, {}, stop_at_players, pieces).run()
    assert {p.suffix for p in pieces.dir.iterdir()} == {".npz", ".json"}

    redone = []
    monkeypatch.setattr(motion, "_step", lambda *a: redone.append("camera"))
    monkeypatch.setattr(motion, "_blobs", lambda *a: redone.append("ball") or iter(()))
    session = InferenceSession(provider, tmp_path / "cache", (1, 1))
    raw = pipeline.Pipeline(clips[False], session, SETTINGS, 0, syn.SECONDS * syn.FPS, {}, store=pieces).run()
    server.shutdown()
    assert redone == [] and session.cached == 1  # the scene answer was cached, the rest is new
    check(analysis.build(raw, {}))

@pytest.mark.parametrize("kind", ["openai_compatible", "anthropic"])
def test_the_analysis_waits_while_the_service_is_down(clips, tmp_path, kind):
    """Down for a while, then asking to slow down: the run waits it out and misses nothing."""
    lines = []

    def tune(session):
        session.outage_waits, session.log = (0.3, 0.6), lines.append

    down = lambda n: 503 if 4 <= n < 16 else 429 if 22 <= n < 30 else None
    raw, result, session, server = run(clips[False], tmp_path, kind, tune=tune, down=down)
    assert server.refused == 20 and result["gaps"] == []
    assert any("Waiting" in x for x in lines) and any("lowered to" in x for x in lines)
    assert any("answers again" in x for x in lines)
    check(result)


def test_a_long_outage_stops_the_run(clips, tmp_path):
    def tune(session):
        session.outage_waits, session.outage_limit = (0.2,), 1.0

    with pytest.raises(Unreachable, match="unavailable for"):
        run(clips[False], tmp_path, "openai_compatible", tune=tune, down=lambda n: 503 if n > 3 else None)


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


@pytest.mark.parametrize("coords", ["pixel", "norm1000"])
def test_a_misplaced_rim_is_corrected_by_a_closeup(clips, tmp_path, coords):
    oracle = syn.Oracle(coords=coords, rim_shift=(-70, 90))
    raw, result, _, server = run(clips[False], tmp_path, "openai", coords=coords, oracle=oracle)
    assert server.oracle.requests.count("rim") == 1
    assert raw.setup["rim_check"]["corrected"] and raw.setup["rim_check"]["closeup"] == "confirmed"
    true = syn.rim_box(1, False)
    rim = raw.setup["rim_points"][0]
    assert math.dist((rim["x"], rim["y"]), ((true[0] + true[2]) / 2, (true[1] + true[3]) / 2)) < 4
    assert result["calibration"]["rim_corrected"]
    check(result)


def test_a_misplaced_rim_the_closeup_cannot_settle_is_flagged(clips, tmp_path):
    oracle = syn.Oracle(rim_shift=(-70, 90), closeup=False)
    raw, result, _, _ = run(clips[False], tmp_path, "anthropic", oracle=oracle)
    c = result["calibration"]
    assert not raw.setup["rim_check"]["corrected"] and c["rim_doubt"]["decided"] == 3
    true = syn.rim_box(1, False)
    assert math.dist((c["rim_doubt"]["x"], c["rim_doubt"]["y"]), ((true[0] + true[2]) / 2, (true[1] + true[3]) / 2)) < 20
    assert len(result["shots"]) < 3
    d = c["rim_doubt"]  # what "Use the suggested rim" sends
    fixed = analysis.build(raw, {"calibration": {"rims": [{k: d[k] for k in ("frame", "side", "x", "y", "w")}]}})
    assert [s["result"] for s in fixed["shots"]] == [r for *_, r in syn.SHOTS] and fixed["calibration"]["rim_doubt"] is None


def test_an_impossible_court_is_refused(clips, tmp_path):
    raw, result, _, _ = run(clips[False], tmp_path, "anthropic")
    four = raw.setup["court_points"][:3]  # three points and the rim fit nearly any camera
    few = analysis.build(raw, {"calibration": {"points": four}})
    assert few["calibration"]["ok"]  # placed by hand: trusted
    raw.setup["court_points"] = four
    auto = analysis.build(raw, {})
    assert not auto["calibration"]["ok"] and "too few" in auto["calibration"]["problems"][0]
    assert auto["players"][0]["stats"]["distance_m"] is None
    # Points that fit a camera exactly but put the floor in the wrong place: players come out giants.
    names = ["left_key_baseline_far", "left_freethrow_line_near", "left_freethrow_line_far", "left_freethrow_circle_top",
             "left_three_point_top", "left_corner_far"]
    from bball_ainalyst.court import landmarks
    import numpy as np
    known, P = landmarks(syn.SPEC), syn.camera(0, False)
    shrunk = []
    for n in names:
        x, y, z = known[n]
        (u, v), _ = syn.project(P, (syn.RIM[0] + (x - syn.RIM[0]) / 3, syn.RIM[1] + (y - syn.RIM[1]) / 3, 0))
        shrunk.append({"frame": 0, "name": n, "x": float(u), "y": float(v)})
    wrong = analysis.build(raw, {"calibration": {"points": shrunk, "rims": []}})
    problems = wrong["calibration"]["problems"]
    assert any("m tall" in p for p in problems), problems
