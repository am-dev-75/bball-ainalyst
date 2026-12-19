# Copyright 2026 Andrea Marson
# SPDX-License-Identifier: Apache-2.0
"""HTTP servers that speak the real Anthropic and OpenAI wire formats."""
from __future__ import annotations

import base64
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np


def _decode(b64):
    return cv2.imdecode(np.frombuffer(base64.b64decode(b64), np.uint8), cv2.IMREAD_COLOR)


def _unpack(parts):
    """Content parts -> (images, label before each image, prompt)."""
    images, labels, last = [], [], ""
    for p in parts:
        if p["type"] in ("text", "input_text"):
            last = p["text"]
        else:
            url = p["source"]["data"] if "source" in p else p["image_url"]["url"] if isinstance(p["image_url"], dict) else p["image_url"]
            images.append(_decode(url.split("base64,")[-1]))
            labels.append(last)
    return images, labels, last


def stage_of(schema):
    keys = set(schema["properties"])
    for stage, mark in (("setup", "landmarks"), ("track", "frames"), ("shot", "is_shot"), ("events", "events"), ("report", "headline"),
                        ("rim", "closeups")):
        if mark in keys:
            return stage
    raise AssertionError(keys)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _json(self, body, status=200, headers=None):
        raw = json.dumps(body).encode()
        self.send_response(status)
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        self._json({"object": "list", "data": [{"id": "fake-model", "object": "model", "type": "model", "created": 0, "owned_by": "x",
                                                "display_name": "Fake", "created_at": "2026-01-01T00:00:00Z"}],
                    "has_more": False, "first_id": "fake-model", "last_id": "fake-model"})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        s = self.server
        s.bodies.append({k: v for k, v in body.items() if k not in ("messages", "input")})
        key = self.headers.get("x-api-key") or self.headers.get("authorization", "").removeprefix("Bearer ")
        if key == "bad":
            return self._json({"type": "error", "error": {"type": "authentication_error", "message": "invalid key"}}, 401)
        with s.count_lock:
            s.posts += 1
            status = s.down(s.posts) if s.down else None
        if status:  # the service is down or asks to slow down; retry-after-ms keeps the SDK's own retries quick
            s.refused += 1
            return self._json({"type": "error", "error": {"type": "overloaded_error", "message": f"down ({status})"}},
                              status, {"retry-after-ms": "5", "retry-after": "0"})
        if self.path.endswith("/messages"):
            self._anthropic(body, s.oracle)
        elif self.path.endswith("/responses"):
            fmt = body["text"]["format"]
            assert fmt["strict"] and body["store"] is False
            images, labels, prompt = _unpack(body["input"][0]["content"])
            text = json.dumps(s.oracle.answer(fmt["name"], prompt, images, labels))
            self._json({"id": "r", "object": "response", "created_at": 0, "model": body["model"], "status": "completed",
                        "parallel_tool_calls": True, "tool_choice": "auto", "tools": [],
                        "output": [{"type": "message", "id": "m", "role": "assistant", "status": "completed",
                                    "content": [{"type": "output_text", "text": text, "annotations": []}]}],
                        "usage": {"input_tokens": 1000, "output_tokens": 100, "total_tokens": 1100,
                                  "input_tokens_details": {"cached_tokens": 0}, "output_tokens_details": {"reasoning_tokens": 0}}})
        else:
            if s.no_schema and body.get("response_format"):
                return self._json({"error": {"message": "response_format json_schema is not supported"}}, 400)
            images, labels, prompt = _unpack(body["messages"][1]["content"])
            schema = (body["response_format"]["json_schema"]["schema"] if body.get("response_format")
                      else json.loads(prompt[prompt.rindex("matches this schema:\n") + 21:]))
            stage = stage_of(schema)
            text = json.dumps(s.oracle.answer(stage, prompt, images, labels))
            assert body["stream"]
            # Too much to write for the token limit: half an answer, then "length".
            cut = stage == "track" and s.cut_over and len(images) > s.cut_over
            s.cuts += cut
            text = text[:len(text) // 2] if cut else text
            broken = (stage == "track" and s.break_over and len(images) > s.break_over) or \
                bool(s.fail and s.fail(stage, labels))
            s.breaks += broken
            text = f"Sure!\n```json\n{text}\n```" if s.no_schema else text
            base = {"id": "c", "object": "chat.completion.chunk", "created": 0, "model": body["model"]}
            chunks = [{"delta": {"role": "assistant", "content": "", "reasoning": "hmm"}}] + [
                {"delta": {"content": text[i:i + 400]}} for i in range(0, len(text), 400)] + [{"delta": {}, "finish_reason": "length" if cut else "stop"}]
            self.send_response(200)
            self.send_header("content-type", "text/event-stream")
            self.end_headers()
            for c in chunks[:2] if broken else chunks:
                self.wfile.write(f"data: {json.dumps({**base, 'choices': [{'index': 0, 'finish_reason': None, **c}]})}\n\n".encode())
            if broken:  # as OpenRouter reports a host that gave up half way
                error = {"message": "Upstream error from Alibaba: Model output became abnormal", "code": 502}
                self.wfile.write(f"data: {json.dumps({'error': error})}\n\ndata: [DONE]\n\n".encode())
                return
            usage = {"prompt_tokens": 1000, "completion_tokens": 100, "total_tokens": 1100}
            self.wfile.write(f"data: {json.dumps({**base, 'choices': [], 'usage': usage})}\n\ndata: [DONE]\n\n".encode())

    def _anthropic(self, body, oracle):
        if self.server.no_effort and "effort" in body["output_config"]:
            return self._json({"type": "error", "error": {"type": "invalid_request_error",
                                                          "message": "This model does not support the effort parameter."}}, 400)
        images, labels, prompt = _unpack(body["messages"][0]["content"])
        text = json.dumps(oracle.answer(stage_of(body["output_config"]["format"]["schema"]), prompt, images, labels))
        events = [
            {"type": "message_start", "message": {"id": "m", "type": "message", "role": "assistant", "content": [], "model": body["model"],
                                                  "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 1000, "output_tokens": 1}}},
            {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": "", "signature": ""}},
            {"type": "content_block_stop", "index": 0},
            {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}},
            *({"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": text[i:i + 400]}}
              for i in range(0, len(text), 400)),
            {"type": "content_block_stop", "index": 1},
            {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None}, "usage": {"output_tokens": 100}},
            {"type": "message_stop"}]
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.end_headers()
        for e in events:
            self.wfile.write(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n".encode())


def serve(oracle, no_schema=False, no_effort=False, cut_over=0, break_over=0, fail=None, down=None):
    s = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    s.oracle, s.no_schema, s.no_effort, s.bodies = oracle, no_schema, no_effort, []
    s.cut_over, s.cuts, s.break_over, s.breaks, s.fail = cut_over, 0, break_over, 0, fail
    # down(n) -> an HTTP status to refuse the n-th request with, or None to answer it
    s.down, s.posts, s.refused, s.count_lock = down, 0, 0, threading.Lock()
    threading.Thread(target=s.serve_forever, daemon=True).start()
    return s, f"http://127.0.0.1:{s.server_port}"
