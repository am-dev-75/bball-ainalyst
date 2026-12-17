"""The API behind the UI, driven the way the browser drives it."""
import json
import time

import pytest
import synthetic as syn
from fake_servers import serve
from fastapi.testclient import TestClient

from bball_ainalyst import config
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

    result = client.get(base).json()["result"]
    p2 = next(p for p in result["players"] if p["id"] == "P2")
    assert p2["stats"]["points"] == 5
    assert client.get(f"{base}/court-overlay?frame=10").json()["lines"]
    report = client.post(f"{base}/players/P2/report")
    assert report.status_code == 200 and client.get(base).json()["reports"]["P2"]["headline"]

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

    for q in (guess, result):
        assert KEY not in json.dumps(q)
    assert client.delete(base).status_code == 200 and client.get(base).status_code == 404
    assert clip.exists()
    server.shutdown()
