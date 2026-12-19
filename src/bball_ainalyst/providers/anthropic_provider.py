# Copyright 2026 Andrea Marson
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import base64
import re

import anthropic

from .base import (BUSY, BadOutput, CutOff, Interrupted, InferenceProvider, InferenceRequest, InferenceResult,
                   ModelInfo, ProviderError, Unavailable, Usage, parse_json, retry_after)

# These models accept up to 4784 visual tokens per image; older ones shrink above 1568.
_HIGH_RES = re.compile(r"(fable|mythos|opus|sonnet|haiku)-[5-9]|opus-4-[78]")


class AnthropicProvider(InferenceProvider):
    """Anthropic Messages API, or any gateway that speaks it (set a base URL)."""

    def __init__(self, config):
        super().__init__(config)
        kwargs = {"max_retries": 4, "timeout": 600.0}
        if config.api_key:
            kwargs["api_key"] = config.api_key
        if config.base_url:
            kwargs["base_url"] = config.base_url
        # Without an explicit key the SDK reads ANTHROPIC_API_KEY or an `ant auth login` profile.
        self.client = anthropic.Anthropic(**kwargs)
        self._no_effort = False

    def max_image_tokens(self) -> int:
        return 4784 if _HIGH_RES.search(self.config.model) else 1568

    def infer(self, request: InferenceRequest) -> InferenceResult:
        content: list[dict] = []
        for img in request.images:
            if img.label:
                content.append({"type": "text", "text": img.label})
            content.append({"type": "image", "source": {
                "type": "base64", "media_type": "image/jpeg",
                "data": base64.b64encode(img.jpeg).decode()}})
        content.append({"type": "text", "text": request.prompt})
        try:
            msg = self._send(request, content)
        except anthropic.AuthenticationError as e:
            raise ProviderError("Anthropic rejected the API key. Check it in Settings.") from e
        except anthropic.NotFoundError as e:
            raise ProviderError(f"Anthropic does not know the model '{self.config.model}'.") from e
        except anthropic.RateLimitError as e:
            raise Unavailable(f"Anthropic asks to slow down: {e.message}", retry_after(e), True) from e
        except anthropic.APIStatusError as e:
            if e.status_code in BUSY:
                raise Unavailable(f"Anthropic is busy or unavailable (error {e.status_code}): {e.message}",
                                  retry_after(e)) from e
            kind = Interrupted if e.status_code >= 500 else ProviderError
            raise kind(f"Anthropic error {e.status_code}: {e.message}") from e
        except anthropic.APIConnectionError as e:  # timeouts included
            raise Unavailable(f"Could not reach {self.config.base_url or 'Anthropic'}.") from e
        except (anthropic.AnthropicError, TypeError) as e:  # raised when no credentials are found
            raise ProviderError(f"Anthropic client error: {e}") from e

        u = msg.usage
        usage = Usage((u.input_tokens or 0) + (u.cache_read_input_tokens or 0)
                      + (u.cache_creation_input_tokens or 0), u.output_tokens or 0)
        if msg.stop_reason == "refusal":
            raise ProviderError("The model declined this request.")
        if msg.stop_reason == "max_tokens":
            raise CutOff(usage)
        text = "".join(b.text for b in msg.content if b.type == "text")
        try:
            return InferenceResult(parse_json(text), usage, msg.model)
        except ValueError as e:
            raise BadOutput(f"The model did not return valid JSON: {e}", usage) from e

    def _send(self, request: InferenceRequest, content: list[dict]):
        while True:
            output = {"format": {"type": "json_schema", "schema": request.schema}}
            if not self._no_effort:
                output["effort"] = "low" if request.effort == "off" else request.effort  # it cannot be turned off
            try:
                with self.client.messages.stream(
                    model=self.config.model, max_tokens=request.max_tokens,
                    system=request.system, output_config=output,
                    messages=[{"role": "user", "content": content}],
                ) as stream:
                    for event in stream:
                        request.tick(len(getattr(event, "text", "") or "") if event.type == "text" else 0)
                    return stream.get_final_message()
            except anthropic.BadRequestError as e:
                if "effort" in str(e).lower() and not self._no_effort:
                    self._no_effort = True  # models such as Haiku 4.5 have no effort setting
                    continue
                raise

    def list_models(self) -> list[ModelInfo]:
        try:
            return [ModelInfo(m.id) for m in self.client.models.list(limit=100)]
        except anthropic.AuthenticationError as e:
            raise ProviderError("Anthropic rejected the API key.") from e
        except (anthropic.AnthropicError, TypeError) as e:
            raise ProviderError(f"Could not list models: {e}") from e
