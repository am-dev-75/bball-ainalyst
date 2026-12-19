# Copyright 2026 Andrea Marson
# SPDX-License-Identifier: Apache-2.0
"""Runs requests for one analysis: caching, validation, cost tracking, cancellation."""
from __future__ import annotations

import hashlib
import json
import threading
import time
from pathlib import Path

import jsonschema

from .base import BadOutput, CutOff, InferenceProvider, Interrupted, InferenceRequest, ProviderError, Usage

# USD per million tokens (input, output), from the providers' price pages, December 2026.
# Override or extend in Settings; a model without a price shows tokens only.
PRICES = {
    "claude-fable-5-2": (8, 40), "claude-opus-5-5": (4, 20), "claude-opus-5": (5, 25),
    "claude-sonnet-5-5": (2, 10), "claude-sonnet-5": (2, 10), "claude-haiku-5-5": (0.10, 0.50),
    "claude-haiku-4-5": (1, 5),
    "gpt-6.3-astra": (8, 40), "gpt-6.2-sol": (2, 10), "gpt-6.1-terra": (1, 5), "gpt-6-luna": (0.10, 0.50),
}


class Cancelled(Exception):
    pass


class BudgetExceeded(ProviderError):
    pass


def price_for(model: str, overrides: dict | None = None) -> tuple[float, float] | None:
    table = {**PRICES, **{k: tuple(v) for k, v in (overrides or {}).items()}}
    return table.get(model)


def cost(usage: Usage, price) -> float | None:
    if usage.charged is not None:
        return usage.charged
    if price is None:
        return None
    return (usage.input_tokens * price[0] + usage.output_tokens * price[1]) / 1e6


class InferenceSession:
    def __init__(self, provider: InferenceProvider, cache_dir: Path, price=None,
                 max_cost: float | None = None, cancel: threading.Event | None = None):
        self.provider, self.cache_dir, self.price, self.max_cost = provider, cache_dir, price, max_cost
        self.cancel = cancel or threading.Event()
        self.usage, self.calls, self.cached = Usage(), 0, 0
        self.spent: float | None = 0.0  # None once a request has no known cost
        self.all_charged = True  # every cost so far was stated by the service itself
        self._lock = threading.Lock()
        self._live: dict[int, list] = {}  # requests under way: [start time, characters received]
        cache_dir.mkdir(parents=True, exist_ok=True)

    def summary(self) -> dict:
        with self._lock:
            live = list(self._live.values())
        return {"waiting": len(live), "waiting_s": round(time.monotonic() - min(x[0] for x in live)) if live else 0,
                "receiving_tokens": sum(x[1] for x in live) // 4,  # about four characters each
                "input_tokens": self.usage.input_tokens, "output_tokens": self.usage.output_tokens,
                "calls": self.calls, "cached_calls": self.cached, "cost_usd": self.spent if self.calls or self.price else None,
                "cost_source": "charged" if self.calls and self.all_charged else "list_price",
                "provider": self.provider.config.name, "model": self.provider.config.model}

    def _key(self, r: InferenceRequest) -> str:
        c = self.provider.config
        h = hashlib.sha256(json.dumps([c.kind, c.base_url, c.model, c.coords, r.stage, r.system, r.prompt,
                                       r.schema, r.effort], sort_keys=True).encode())
        for img in r.images:
            h.update(img.label.encode() + b"\0" + hashlib.sha256(img.jpeg).digest())
        return h.hexdigest()

    def _bill(self, usage: Usage) -> None:
        with self._lock:
            self.usage.input_tokens += usage.input_tokens
            self.usage.output_tokens += usage.output_tokens
            self.calls += 1
            c = cost(usage, self.price)
            self.spent = None if c is None or self.spent is None else self.spent + c
            self.all_charged = self.all_charged and usage.charged is not None

    def _call(self, request: InferenceRequest):
        """Run one request so that Stop and the time limit work even while the server is silent."""
        live, done, box, given_up = [time.monotonic(), 0], threading.Event(), {}, threading.Event()

        def tick(chars: int):
            live[1] += chars
            if given_up.is_set():
                raise Cancelled

        def work():
            try:
                box["result"] = self.provider.infer(InferenceRequest(**{**request.__dict__, "tick": tick}))
            except BaseException as e:
                box["error"] = e
            done.set()

        with self._lock:
            self._live[id(live)] = live
        try:
            threading.Thread(target=work, daemon=True).start()
            while not done.wait(0.2):
                if self.cancel.is_set():
                    raise Cancelled
                if time.monotonic() - live[0] > self.provider.time_limit:
                    raise ProviderError(f"{self.provider.config.model} did not finish an answer within "
                                        f"{self.provider.time_limit / 60:.0f} minutes ({request.stage}). Try another model, "
                                        "or fewer frames per request. Finished requests are cached.")
        finally:
            given_up.set()
            with self._lock:
                self._live.pop(id(live), None)
        if "error" in box:
            raise box["error"]
        return box["result"]

    retry_waits = (3.0, 10.0)  # seconds before asking again when the server breaks off an answer

    def _call_again(self, request: InferenceRequest):
        """_call, asking again when the server breaks off or fails on its side."""
        for wait in (*self.retry_waits, None):
            try:
                return self._call(request)
            except Interrupted as e:
                if wait is None:
                    raise Interrupted(f"The server broke off the answer {len(self.retry_waits) + 1} times ({request.stage}): {str(e).rstrip('.')}. "
                                      "This is usually a passing problem of the service. Finished requests are cached, "
                                      "so trying again later continues from here; another model may also help.") from e
                if self.cancel.wait(wait):
                    raise Cancelled from e

    def infer(self, request: InferenceRequest) -> dict:
        path = self.cache_dir / f"{self._key(request)}.json"
        if path.exists():
            with self._lock:
                self.cached += 1
            return json.loads(path.read_text("utf-8"))
        original, error = request.prompt, None
        for _ in range(2):  # one corrective retry when the JSON is unusable
            if self.cancel.is_set():
                raise Cancelled
            spent = self.spent
            if self.max_cost and spent is not None and spent >= self.max_cost:
                raise BudgetExceeded(f"Stopped at the ${self.max_cost:.2f} spending limit (about ${spent:.2f} used). "
                                     "Finished requests are cached, so a new run continues from here.")
            if error:
                request = InferenceRequest(**{**request.__dict__, "prompt":
                                              f"{original}\n\nYour previous answer was rejected: {error}"})
            try:
                result = self._call_again(request)
            except CutOff as e:
                self._bill(e.usage)
                if request.splittable:
                    raise
                error = str(e)
                continue
            except BadOutput as e:
                self._bill(e.usage)
                error = str(e)
                continue
            self._bill(result.usage)
            try:
                jsonschema.validate(result.data, request.schema)
            except jsonschema.ValidationError as e:
                error = e.message[:300]
                continue
            tmp = path.with_suffix(f".{threading.get_ident()}.tmp")
            tmp.write_text(json.dumps(result.data), "utf-8")
            tmp.replace(path)
            return result.data
        raise ProviderError(f"The model returned an unusable answer twice ({request.stage}): {error}")
