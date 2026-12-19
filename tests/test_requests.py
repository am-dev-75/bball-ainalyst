# Copyright 2026 Andrea Marson
# SPDX-License-Identifier: Apache-2.0
"""How single requests behave: silent servers, Stop, gateway options."""
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from bball_ainalyst import config
from bball_ainalyst.providers import InferenceRequest, ProviderConfig, ProviderError, create_provider
from bball_ainalyst.providers.openai_provider import OpenAICompatibleProvider
from bball_ainalyst.providers.session import Cancelled, InferenceSession

SCHEMA = {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"], "additionalProperties": False}
ASK = InferenceRequest("setup", "system", "prompt", SCHEMA)


@pytest.fixture
def gateway(monkeypatch):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            s = self.server
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            s.bodies.append(body)
            if s.refuse(body):
                raw = json.dumps({"error": {"message": s.refusal[1]}}).encode()
                self.send_response(s.refusal[0])
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(raw)))
                self.end_headers()
                return self.wfile.write(raw)
            self.send_response(200)
            self.send_header("content-type", "text/event-stream")
            self.end_headers()
            try:
                while s.silent:  # as OpenRouter does while a model thinks
                    self.wfile.write(b": OPENROUTER PROCESSING\n\n")
                    self.wfile.flush()
                    time.sleep(0.1)
                for d in ({"reasoning": "x" * 400}, {"content": '{"a": 1}'}):
                    c = {"id": "c", "object": "chat.completion.chunk", "created": 0, "model": "m", "choices": [{"index": 0, "delta": d, "finish_reason": None}]}
                    self.wfile.write(f"data: {json.dumps(c)}\n\n".encode())
                    self.wfile.flush()
                    time.sleep(s.pause)
                u = {"id": "c", "object": "chat.completion.chunk", "created": 0, "model": "m", "choices": [],
                     "usage": {"prompt_tokens": 1000, "completion_tokens": 100, "total_tokens": 1100, "cost": 0.0123}}
                self.wfile.write(f"data: {json.dumps(u)}\n\n".encode())
                self.wfile.write(b"data: [DONE]\n\n")
            except OSError:
                pass

    s = ThreadingHTTPServer(("127.0.0.1", 0), H)
    s.daemon_threads = True
    s.bodies, s.silent, s.pause, s.refuse = [], False, 0, lambda body: False
    s.refusal = 404, "No endpoints found that can handle the requested parameters."
    threading.Thread(target=s.serve_forever, daemon=True).start()
    monkeypatch.setattr(OpenAICompatibleProvider, "_openrouter", True)
    s.make = lambda tmp: InferenceSession(create_provider(ProviderConfig(
        "g", "openai_compatible", "G", "m", f"http://127.0.0.1:{s.server_port}/v1")), tmp / "cache")
    yield s
    s.silent = False
    s.shutdown()


def test_thinking_is_limited_and_progress_is_visible(gateway, tmp_path):
    gateway.pause = 0.6
    session, seen = gateway.make(tmp_path), []
    t = threading.Thread(target=lambda: seen.append(session.infer(ASK)))
    t.start()
    time.sleep(0.5)
    live = session.summary()
    t.join()
    assert live["waiting"] == 1 and live["receiving_tokens"] >= 100
    assert seen == [{"a": 1}] and session.summary()["waiting"] == 0
    assert gateway.bodies[0]["reasoning"] == {"effort": "low"} and gateway.bodies[0]["provider"] == {"require_parameters": True}


def test_stop_works_while_the_server_is_silent(gateway, tmp_path):
    gateway.silent = True
    session = gateway.make(tmp_path)
    threading.Timer(0.5, session.cancel.set).start()
    start = time.time()
    with pytest.raises(Cancelled):
        session.infer(ASK)
    assert time.time() - start < 2


def test_a_silent_request_ends(gateway, tmp_path):
    gateway.silent = True
    session = gateway.make(tmp_path)
    session.provider.time_limit = 0.6
    with pytest.raises(ProviderError, match="did not finish"):
        session.infer(ASK)


def test_unsupported_options_are_dropped(gateway, tmp_path):
    gateway.refuse = lambda b: "reasoning" in b or b.get("response_format", {}).get("type") == "json_schema"
    assert gateway.make(tmp_path).infer(ASK) == {"a": 1}
    last = gateway.bodies[-1]
    assert last["response_format"] == {"type": "json_object"} and "matches this schema" in json.dumps(last["messages"])


def test_coordinate_scale_by_family():
    assert [config.usual_coords(m) for m in ("qwen/qwen3.8-flash", "google/gemini-3.8-flash", "qwen2.5vl:7b", "openai/gpt-6-luna")] \
        == ["norm1000", "norm1000", "pixel", "pixel"]


def test_the_charged_cost_is_used(gateway, tmp_path):
    session = gateway.make(tmp_path)
    session.price = (100, 100)  # list prices give way to what was really charged
    session.infer(ASK)
    s = session.summary()
    assert s["cost_usd"] == pytest.approx(0.0123) and s["cost_source"] == "charged"
    session.max_cost = 0.01
    with pytest.raises(ProviderError, match="spending limit"):
        session.infer(InferenceRequest("setup", "system", "another", SCHEMA))


def local_session(gateway, monkeypatch, tmp, reasoning):
    monkeypatch.setattr(OpenAICompatibleProvider, "_openrouter", False)
    return InferenceSession(create_provider(ProviderConfig(
        "l", "openai_compatible", "L", "m", f"http://127.0.0.1:{gateway.server_port}/v1", reasoning=reasoning)), tmp / "cache")


def test_a_local_server_gets_no_reasoning_option_unless_asked(gateway, monkeypatch, tmp_path):
    local_session(gateway, monkeypatch, tmp_path, "").infer(ASK)
    assert not {"reasoning", "reasoning_effort", "think", "chat_template_kwargs"} & set(gateway.bodies[-1])


def test_reasoning_can_be_held_low_or_turned_off(gateway, monkeypatch, tmp_path):
    deep = InferenceRequest("setup", "system", "prompt", SCHEMA, effort="medium")
    local_session(gateway, monkeypatch, tmp_path, "low").infer(deep)
    assert gateway.bodies[-1]["reasoning_effort"] == "low"
    local_session(gateway, monkeypatch, tmp_path, "off").infer(deep)  # asked again: not the answer given with thought
    body = gateway.bodies[-1]
    assert body["reasoning_effort"] == "none" and body["think"] is False
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert len(gateway.bodies) == 2


def test_a_server_that_refuses_the_reasoning_switch_still_answers(gateway, monkeypatch, tmp_path):
    gateway.refuse = lambda b: "think" in b
    gateway.refusal = 400, "Unrecognized request argument supplied: think"
    assert local_session(gateway, monkeypatch, tmp_path, "off").infer(ASK) == {"a": 1}
    assert "think" not in gateway.bodies[-1]


def test_openrouter_turns_reasoning_off_its_own_way(gateway, tmp_path):
    session = gateway.make(tmp_path)
    session.provider.config.reasoning = "off"
    session.infer(ASK)
    assert gateway.bodies[-1]["reasoning"] == {"enabled": False}
