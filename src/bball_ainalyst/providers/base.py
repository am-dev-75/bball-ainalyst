# Copyright 2026 Andrea Marson
# SPDX-License-Identifier: Apache-2.0
"""The contract every inference backend implements.

The rest of the app only knows this module. It sends images, a prompt and a JSON
schema, and gets parsed JSON back. To add a backend, subclass InferenceProvider
and register it in providers/__init__.py.
"""
from __future__ import annotations

import json
import math
import re
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Image:
    jpeg: bytes
    label: str = ""  # sent as text right before the image


@dataclass
class InferenceRequest:
    stage: str  # setup | track | shot | events | report
    system: str
    prompt: str
    schema: dict
    images: list[Image] = field(default_factory=list)
    effort: str = "low"
    max_tokens: int = 16000
    splittable: bool = False  # True: a reply cut off or broken off is raised at once, for the caller to split the work
    tick: Callable[[int], None] = lambda n: None  # call with the characters received; raises to stop


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    charged: float | None = None  # USD, when the service states what it charged


@dataclass
class InferenceResult:
    data: dict
    usage: Usage
    model: str


@dataclass
class ModelInfo:
    id: str
    price: tuple[float, float] | None = None  # USD per million tokens (input, output), if the server says


class ProviderError(RuntimeError):
    """A failure worth showing to the user as is."""


class CutOff(ProviderError):
    """The reply hit max_tokens. Asking the same thing again usually ends the same way."""

    def __init__(self, usage):
        super().__init__("The reply was cut off at the token limit. Use fewer frames per request.")
        self.usage = usage


class Interrupted(ProviderError):
    """The server broke off the answer, or failed on its side: worth asking again."""


class BadOutput(ProviderError):
    """The model answered, but not with usable JSON. Carries usage: it was billed."""

    def __init__(self, message: str, usage: Usage | None = None):
        super().__init__(message)
        self.usage = usage or Usage()


@dataclass
class ProviderConfig:
    id: str
    kind: str
    name: str
    model: str = ""
    base_url: str = ""
    api_key: str = ""
    coords: str = "pixel"  # pixel | norm1000 (Qwen-VL, Gemini style)
    concurrency: int = 4


class InferenceProvider(ABC):
    def __init__(self, config: ProviderConfig):
        self.config = config

    @abstractmethod
    def infer(self, request: InferenceRequest) -> InferenceResult: ...

    @abstractmethod
    def list_models(self) -> list[ModelInfo]: ...

    # Image sizing. Boxes come back in the pixels the model saw, so images must be
    # sent at a size the service will not shrink behind our back.
    time_limit = 600.0  # seconds for one request, retries included
    patch = 28
    token_factor = 1.0

    def max_image_tokens(self) -> int:
        return 1568

    def image_tokens(self, w: int, h: int) -> int:
        return math.ceil(math.ceil(w / self.patch) * math.ceil(h / self.patch) * self.token_factor)

    def fit_size(self, w: int, h: int, max_edge: int) -> tuple[int, int]:
        scale = min(1.0, max_edge / max(w, h))
        while True:
            fw, fh = max(1, round(w * scale)), max(1, round(h * scale))
            patches = math.ceil(fw / self.patch) * math.ceil(fh / self.patch)
            if patches <= self.max_image_tokens():
                return fw, fh
            scale *= 0.985


def parse_json(text: str) -> dict:
    """Parse model text as a JSON object, tolerating code fences and preambles."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fenced:
        text = fenced.group(1)
    start = text.find("{")
    if start < 0:
        raise ValueError("no JSON object in the reply")
    obj, _ = json.JSONDecoder().raw_decode(text[start:])
    return obj
