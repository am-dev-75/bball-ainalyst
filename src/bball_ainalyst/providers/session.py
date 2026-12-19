# Copyright 2026 Andrea Marson
# SPDX-License-Identifier: Apache-2.0
"""Runs requests for one analysis: caching, validation, cost tracking, cancellation."""
from __future__ import annotations

import hashlib
import json
import threading
import time
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import jsonschema

from .base import capped, BadOutput, CutOff, InferenceProvider, Interrupted, InferenceRequest, ProviderError, Unavailable, Usage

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


class Unreachable(ProviderError):
    """The service stayed unavailable longer than the session waits for it."""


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
        self.log = lambda line: None  # where retries, waits and failures are written down
        # While the service is unavailable every request waits, with longer pauses each time.
        self._pause_until, self._pause_reason, self._outage_since, self._outage_step = 0.0, "", None, 0
        # Requests sent at once: lowered when the service asks to slow down, raised again as answers come.
        self._room = threading.Condition(self._lock)
        self._allowed, self._active, self._peak, self._ok_in_a_row = None, 0, 0, 0
        cache_dir.mkdir(parents=True, exist_ok=True)

    def summary(self) -> dict:
        with self._lock:
            live = list(self._live.values())
        now = time.monotonic()
        return {"paused_s": max(0, round(self._pause_until - now)), "pause_reason": self._pause_reason,
                "unavailable_s": round(now - self._outage_since) if self._outage_since is not None else 0,
                "parallel": self._allowed,
                "waiting": len(live), "waiting_s": round(time.monotonic() - min(x[0] for x in live)) if live else 0,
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
    outage_waits = (5.0, 15.0, 30.0, 60.0, 120.0, 300.0)  # growing pauses while the service is unavailable
    outage_limit = 1800.0  # how long to wait for it in all before giving up

    def _call_again(self, request: InferenceRequest):
        """_call, asking again when the server breaks off or fails on its side, and waiting
        for as long as the service is unavailable."""
        breaks = 0
        while True:
            self._wait_for_service()
            try:
                with self._slot():
                    result = self._call(request)
            except Unavailable as e:
                self._unavailable(e, request.stage)
                continue
            except Interrupted as e:
                if breaks == len(self.retry_waits):
                    self.log(f"{request.stage}: broken off again, giving up on this request: {e}")
                    raise Interrupted(f"The server broke off the answer {breaks + 1} times ({request.stage}): {str(e).rstrip('.')}. "
                                      "This is usually a passing problem of the service. Finished requests are cached, "
                                      "so trying again later continues from here; another model may also help.") from e
                self.log(f"{request.stage}: answer broken off ({e}); asking again in {self.retry_waits[breaks]:.0f} s")
                if self.cancel.wait(self.retry_waits[breaks]):
                    raise Cancelled from e
                breaks += 1
                continue
            self._answered()
            return result

    def _wait_for_service(self):
        while (left := self._pause_until - time.monotonic()) > 0:
            if self.cancel.wait(min(left, 0.5)):
                raise Cancelled

    @contextmanager
    def _slot(self):
        with self._room:
            while self._allowed is not None and self._active >= self._allowed:
                self._room.wait(0.5)
                if self.cancel.is_set():
                    raise Cancelled
            self._active += 1
            self._peak = max(self._peak, self._active)
        try:
            yield
        finally:
            with self._room:
                self._active -= 1
                self._room.notify_all()

    def _answered(self):
        with self._room:
            if self._outage_since is not None:
                self.log(f"The service answers again after {time.monotonic() - self._outage_since:.0f} s")
            self._outage_since, self._outage_step, self._pause_reason = None, 0, ""
            self._ok_in_a_row += 1
            if self._allowed is not None and self._ok_in_a_row >= 10:
                self._allowed, self._ok_in_a_row = self._allowed + 1, 0
                if self._allowed > self._peak:
                    self._allowed = None
                self.log(f"Parallel requests raised to {self._allowed or self._peak}")
                self._room.notify_all()

    def _unavailable(self, e: Unavailable, stage: str):
        with self._room:
            now = time.monotonic()
            self._ok_in_a_row = 0
            if self._outage_since is None:
                self._outage_since = now
            elif now - self._outage_since > self.outage_limit:
                self.log(f"{stage}: still unavailable after {self.outage_limit / 60:.0f} minutes, stopping: {e}")
                raise Unreachable(f"{self.provider.config.name} was unavailable for {self.outage_limit / 60:.0f} minutes "
                                  f"({stage}): {str(e).rstrip('.')}. Finished requests are cached: start the analysis "
                                  "again when the service is back, and it continues from here.") from e
            if e.rate_limited:
                lower = max(1, (self._allowed or self._peak) // 2)
                if lower != self._allowed:
                    self._allowed = lower
                    self.log(f"Parallel requests lowered to {lower}")
            if now >= self._pause_until:  # the first failure since the last pause ended
                wait = max(self.outage_waits[min(self._outage_step, len(self.outage_waits) - 1)], e.retry_after or 0)
                self._outage_step += 1
                self._pause_until, self._pause_reason = now + wait, str(e)
                self.log(f"{stage}: {str(e).rstrip('. ')}. Waiting {wait:.0f} s before asking again.")

    def infer(self, request: InferenceRequest) -> dict:
        # Applied before the cache key: a new ceiling must not reuse answers given with more thought.
        request = replace(request, effort=capped(request.effort, self.provider.config.reasoning))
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
                self.log(f"{request.stage}: unusable answer ({error[:200]}); asking again")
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
