# Copyright 2026 Andrea Marson
# SPDX-License-Identifier: Apache-2.0
"""The API behind the UI, driven the way the browser drives it."""
import json
import os
import shutil
import time

import pytest
import synthetic as syn
from fake_servers import serve
from fastapi.testclient import TestClient

from bball_ainalyst import config, video
from bball_ainalyst.server import create_app

KEY = "sk-secret-test-value"


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("BBALL_DATA_DIR", str(tmp_path / "data"))
    for k in config.ENV_KEYS.values():
        monkeypatch.delenv(k, raising=False)
    return TestClient(create_app(), base_url="http://localhost:8321")


def wait(c, pid, limit=240):
    end = time.time() + limit
    while time.time() < end:
        job = c.get(f"/api/projects/{pid}/job").json()
        if job and job["done"]:
            return job
        time.sleep(0.2)
    raise AssertionError("job did not finish")


def settings(c, **provider):
    p = {"id": "openai", "kind": "openai", "name": "OpenAI", "model": "fake-model", **provider}
    return c.put("/api/settings", json={"active": "openai", "providers": [p]})


def test_keys_stay_on_the_server(client):
    r = settings(client, api_key=KEY)
    assert r.status_code == 200 and KEY not in r.text and KEY not in client.get("/api/settings").text
    assert client.get("/api/settings").json()["providers"][0]["key_source"] == "saved"
    assert config.settings_path().stat().st_mode & 0o077 == 0
    assert settings(client).json()["providers"][0]["key_source"] == "saved"  # kept when not resent
    moved = settings(client, base_url="http://elsewhere.example/v1").json()
    assert moved["providers"][0]["key_source"] == ""  # never follows to another server
    settings(client, api_key=KEY)
    assert settings(client, api_key="").json()["providers"][0]["key_source"] == ""


def test_other_sites_are_refused(client):
    assert client.get("/api/settings", headers={"Host": "evil.example"}).status_code == 403
    assert client.get("/api/settings", headers={"Origin": "http://evil.example"}).status_code == 403
    assert client.get("/api/settings", headers={"Origin": "http://localhost:8321"}).status_code == 200
    assert client.get("/api/projects/..%2f..%2fetc").status_code == 404


def test_bad_input(client, tmp_path):
    assert settings(client, base_url="file:///etc/passwd").status_code == 400
    assert client.put("/api/settings", json={"sample_fps": 99}).status_code == 400
    assert client.post("/api/projects/open", json={"path": "/nope.mp4"}).status_code == 400
    bad = tmp_path / "notes.mp4"
    bad.write_text("not a video")
    pid = client.post("/api/projects/open", json={"path": str(bad)}).json()["id"]
    assert wait(client, pid)["error"] and bad.exists()
    assert client.get("/").status_code == 200


def test_whole_flow(client, tmp_path):
    clip = tmp_path / "game.mp4"
    syn.render(clip)
    server, url = serve(syn.Oracle())
    settings(client, api_key=KEY, base_url=url + "/v1")
    client.put("/api/settings", json={"prices": {"fake-model": [1, 1]}})
    with clip.open("rb") as f:
        pid = client.post("/api/projects/upload?name=../game.mp4", content=f.read()).json()["id"]
    assert not wait(client, pid)["error"]
    base = f"/api/projects/{pid}"
    assert client.get(base).json()["name"] == "game.mp4" and client.get(base).json()["result"] is None
    fresh = client.get(base).json()
    assert fresh["range"] == [0, fresh["video"]["duration"]]  # the whole video until something is analysed
    part = client.get(f"{base}/video", headers={"Range": "bytes=0-99"})
    assert part.status_code == 206 and len(part.content) == 100

    rng = {"range": [0, syn.SECONDS]}
    assert client.post(f"{base}/estimate", json={"range": [1, 1.2]}).status_code == 400
    guess = client.post(f"{base}/estimate", json=rng).json()

    # A tiny limit stops the run; what was already paid for is reused afterwards.
    client.put("/api/settings", json={"max_cost": 0.0001})
    client.post(f"{base}/analyze", json=rng)
    assert "limit" in wait(client, pid)["error"].lower()
    client.put("/api/settings", json={"max_cost": 5})
    client.post(f"{base}/analyze", json=rng)
    job = wait(client, pid)
    assert not job["error"], job
    assert job["usage"]["cached_calls"] > 0
    total = job["usage"]["calls"] + job["usage"]["cached_calls"]
    assert abs(total - guess["requests"]) <= 0.4 * total

    page = client.get(base).json()
    assert page["run"]["cost_usd"] == pytest.approx(job["usage"]["cost_usd"]) and page["run"]["cost_source"] == "list_price"
    assert page["spent"]["runs"] == 2 and page["spent"]["cost_usd"] > page["run"]["cost_usd"]  # the stopped run counts
    result = page["result"]
    p2 = next(p for p in result["players"] if p["id"] == "P2")
    assert p2["stats"]["points"] == 5
    assert client.get(f"{base}/court-overlay?frame=10").json()["lines"]
    started = client.post(f"{base}/players/P2/report")
    assert started.status_code == 202
    for _ in range(100):  # written in the background
        status = client.get(f"{base}/players/P2/report").json()
        if not status["writing"]:
            break
        time.sleep(0.05)
    assert status["error"] == "" and status["report"]["headline"] and client.get(base).json()["reports"]["P2"]["headline"]
    assert client.get(base).json()["writing"] == {}
    doc = client.get(f"{base}/players/P2/report.html")
    assert doc.headers["content-type"].startswith("text/html") and "Two-ball dribbling" in doc.text and "<svg" in doc.text
    assert "&lt;b&gt;from range" in doc.text and "<b>from range" not in doc.text  # model text is never markup
    named = client.get(f"{base}/players/P2/report.html?download=true").headers["content-disposition"]
    assert named == 'attachment; filename="game_23_report.html"'
    assert client.get(f"{base}/players/P1/report.html").status_code == 404
    assert client.get(f"{base}/export.json").json()["reports"]["P2"]

    key = result["shots"][0]["key"]
    r = client.patch(f"{base}/edits", json={"shots": {key: {"result": "missed"}}, "players": {"P2": {"name": "=Ann"}}})
    assert r.status_code == 200
    now = client.get(base).json()
    assert now["edited_players"] == ["P2"] and now["reports"] == {}  # a report on old numbers is dropped
    csv = client.get(f"{base}/export.csv").text
    assert "'=Ann" in csv and "fg_made" in csv
    assert json.loads(client.get(f"{base}/export.json").text)["players"]
    client.patch(f"{base}/edits", json={"shots": {key: None}, "players": {"P2": None}})
    assert next(p for p in client.get(base).json()["result"]["players"] if p["id"] == "P2")["stats"]["points"] == 5
    assert client.patch(f"{base}/edits", json={"calibration": {"court": "moon"}}).status_code == 400
    assert client.get(base).json()["result"]["calibration"]["ok"]  # the bad edit was rolled back

    assert client.get(f"{base}/export.mp4").status_code == 404
    assert client.post(f"{base}/video-export", json={}).status_code == 400
    client.patch(f"{base}/edits", json={"players": {"P2": {"name": "Niccolò"}}})
    client.post(f"{base}/video-export", json={"tags": True, "trail": True, "map": True, "captions": True, "court": True, "highlight": ["P2"]})
    assert not wait(client, pid)["error"]
    movie = client.get(f"{base}/export.mp4")
    assert movie.status_code == 200 and "game_analysed.mp4" in movie.headers["content-disposition"]
    out = tmp_path / "out.mp4"
    out.write_bytes(movie.content)
    info = video.probe(out)
    assert (info.width, info.height, info.fps) == (1280, 720, syn.FPS) and abs(info.frames - syn.SECONDS * syn.FPS) <= 1
    if keep := os.environ.get("KEEP_EXPORT"):
        shutil.copy(out, keep)
    client.post(f"{base}/video-export", json={"tags": True})
    client.post(f"{base}/cancel")
    assert "stopped" in wait(client, pid)["error"]
    assert client.get(f"{base}/export.mp4").status_code == 200  # the finished one is kept
    client.patch(f"{base}/edits", json={"players": {"P2": None}})
    assert client.get(f"{base}/export.mp4").status_code == 404  # it showed old results

    for q in (guess, result):
        assert KEY not in json.dumps(q)
    assert client.delete(base).status_code == 200 and client.get(base).status_code == 404
    assert clip.exists()
    server.shutdown()


@pytest.mark.parametrize("kind,given,expected", [
    ("openai_compatible", "https://openrouter.ai/", "https://openrouter.ai/api/v1"),
    ("openai_compatible", "https://openrouter.ai/api/v1/", "https://openrouter.ai/api/v1"),
    ("openai_compatible", "http://localhost:11434", "http://localhost:11434/v1"),
    ("openai_compatible", "http://host/custom/path", "http://host/custom/path"),
    ("anthropic", "https://gateway.example", "https://gateway.example"), ("openai", "", "")])
def test_addresses_are_completed(kind, given, expected):
    assert config.clean_url(kind, given) == expected


def models_server(reply, kind="application/json"):
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.end_headers()
            self.wfile.write(reply.encode())

    s = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    return s, f"http://127.0.0.1:{s.server_port}"


def test_model_list_with_prices(client):
    def entry(id, inputs, prompt):
        return {"id": id, "object": "model", "created": 0, "owned_by": "x", "pricing": {"prompt": prompt, "completion": "0.00000047"},
                "architecture": {"input_modalities": inputs, "output_modalities": ["text"]}}
    s, url = models_server(json.dumps({"object": "list", "data": [
        entry("b/sees", ["text", "image"], "0.00000015"), entry("a/blind", ["text"], "0.1"), entry("c/varies", ["text", "image"], "-1")]}))
    settings(client, kind="openai_compatible", model="b/sees", base_url=url)
    assert client.get("/api/providers/openai/models").json()["models"] == [
        {"id": "b/sees", "price": [0.15, 0.47]}, {"id": "c/varies", "price": None}]
    assert config.load()["listed_prices"]["openai"] == {"b/sees": [0.15, 0.47]}
    s.shutdown()


def test_a_web_page_is_explained(client):
    s, url = models_server("<html>Welcome</html>", "text/html")
    settings(client, kind="openai_compatible", base_url=url)
    r = client.get("/api/providers/openai/models")
    assert r.status_code == 400 and "/v1" in r.json()["detail"]
    s.shutdown()


@pytest.mark.parametrize("url,target", [("https://openrouter.ai/", "gateway"), ("http://localhost:11434/v1", "local"),
                                        ("http://192.168.1.20:8000/v1", "local"), ("https://ai.example.com/v1", "gateway")])
def test_old_combined_entry_is_split(client, url, target):
    old = {"id": "local", "kind": "openai_compatible", "name": "Local or gateway", "model": "m", "base_url": url, "api_key": KEY}
    config.save({**config.DEFAULTS, "active": "local", "providers": config.DEFAULTS["providers"][:2] + [old]})
    s = config.load()
    assert [p["id"] for p in s["providers"]] == ["anthropic", "openai", "gateway", "local"] and s["active"] == target
    assert [p["id"] for p in s["providers"] if p.get("api_key")] == [target]
    shown = client.get("/api/settings").json()
    client.put("/api/settings", json={"active": target, "providers": shown["providers"]})  # saved once from the page
    assert config.provider_config(config.load()).api_key == KEY


def test_an_interrupted_analysis_resumes_when_the_app_starts(client, tmp_path):
    """The app was closed half way: the next start carries on by itself."""
    clip = tmp_path / "game.mp4"
    syn.render(clip)
    server, url = serve(syn.Oracle())
    settings(client, api_key=KEY, base_url=url + "/v1")
    pid = client.post("/api/projects/open", json={"path": str(clip)}).json()["id"]
    assert not wait(client, pid)["error"]
    meta_file = config.data_dir() / "projects" / pid / "project.json"
    meta = json.loads(meta_file.read_text())
    meta["pending"] = {"range": [0, meta["video"]["frames"]]}  # as a run leaves it when the app dies
    meta_file.write_text(json.dumps(meta))

    with TestClient(create_app(), base_url="http://localhost:8321") as restarted:
        job = wait(restarted, pid)
        assert not job["error"] and job["kind"] == "analysis"
        page = restarted.get(f"/api/projects/{pid}").json()
        assert page["result"]["players"] and page["result"]["gaps"] == []
        log = restarted.get(f"/api/projects/{pid}/logs/{page['run']['log']}").text
        assert "Resumed by itself" in log and "Finished" in log and "0 parts left out" in log and KEY not in log
        assert restarted.get(f"/api/projects/{pid}/logs/..%2Fproject.json").status_code == 404
    assert "pending" not in json.loads(meta_file.read_text())
    assert not (meta_file.parent / "work").exists()  # finished pieces are cleared once nothing is missing
    server.shutdown()


def test_keep_awake_while_working():
    from bball_ainalyst.keepawake import KeepAwake
    k = KeepAwake()
    with k:
        with k:  # nested jobs share one request
            first = k._proc
        assert k._proc is first
    assert not k.active


def test_an_old_proxy_is_updated_when_the_app_starts(client, tmp_path):
    """A proxy the browser showed wider than the analysis read: remade, with its results cleared."""
    import subprocess

    import imageio_ffmpeg
    clip = tmp_path / "game.mp4"
    syn.render(clip)
    pid = client.post("/api/projects/open", json={"path": str(clip)}).json()["id"]
    assert not wait(client, pid)["error"]
    folder = config.data_dir() / "projects" / pid
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-y", "-i", str(clip), "-vf", "scale=900:720,setsar=64/45",
                    "-c:v", "libx264", str(folder / "proxy.mp4")], check=True)
    (folder / "raw.json").write_text("{}")
    meta = json.loads((folder / "project.json").read_text())
    meta["edits"]["calibration"] = {"points": [{"frame": 1, "name": "center_spot", "x": 1, "y": 2}]}
    meta["pending"] = {"range": [0, 10]}
    (folder / "project.json").write_text(json.dumps(meta))

    with TestClient(create_app(), base_url="http://localhost:8321") as restarted:
        job = wait(restarted, pid)
        assert not job["error"] and job["kind"] == "import"
        page = restarted.get(f"/api/projects/{pid}").json()
    assert page["video"]["width"] == 1280 and page["updated_video"] and not page["analysed"]
    meta = json.loads((folder / "project.json").read_text())
    assert "calibration" not in meta["edits"] and "pending" not in meta and not (folder / "raw.json").exists()
    assert video.proxy_is_current(folder / "proxy.mp4")
