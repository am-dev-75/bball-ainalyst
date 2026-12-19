# Copyright 2026 Andrea Marson
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import base64
from urllib.parse import urlsplit

import openai

from .base import (BUSY, BadOutput, CutOff, Interrupted, InferenceProvider, InferenceRequest, InferenceResult,
                   ModelInfo, ProviderError, Unavailable, Usage, parse_json, retry_after)


def _data_url(jpeg: bytes) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()


class _OpenAIBase(InferenceProvider):
    patch = 32
    token_factor = 1.2
    service = "OpenAI"

    def __init__(self, config):
        super().__init__(config)
        try:
            self.client = openai.OpenAI(api_key=config.api_key or self.default_key(),
                                        base_url=config.base_url or None,
                                        max_retries=4, timeout=600.0)
        except openai.OpenAIError as e:
            raise ProviderError("No OpenAI API key. Add one in Settings or set OPENAI_API_KEY.") from e
        self._dropped: set[str] = set()

    def default_key(self) -> str | None:
        return None  # the SDK then reads OPENAI_API_KEY

    def max_image_tokens(self) -> int:
        return 2500  # patches; the budget of detail=high, so no model shrinks the frame

    def infer(self, request: InferenceRequest) -> InferenceResult:
        try:
            text, usage, model = self._send(request)
        except openai.AuthenticationError as e:
            raise ProviderError(f"{self.service} rejected the API key. Check it in Settings.") from e
        except openai.NotFoundError as e:
            raise ProviderError(f"{self.service} does not know the model '{self.config.model}'.") from e
        except openai.RateLimitError as e:
            if getattr(e, "code", None) == "insufficient_quota":  # waiting does not bring credit back
                raise ProviderError(f"{self.service} quota used up: {e.message}") from e
            raise Unavailable(f"{self.service} asks to slow down: {e.message}", retry_after(e), True) from e
        except openai.APIStatusError as e:
            if e.status_code in BUSY:
                raise Unavailable(f"{self.service} is busy or unavailable (error {e.status_code}): {e.message}",
                                  retry_after(e)) from e
            kind = Interrupted if e.status_code >= 500 else ProviderError
            raise kind(f"{self.service} error {e.status_code}: {e.message}") from e
        except openai.APIConnectionError as e:  # timeouts included
            raise Unavailable(f"Could not reach {self.config.base_url or self.service}.") from e
        except openai.APIError as e:  # a failure reported in the middle of an answer
            raise Interrupted(f"{self.service} error: {e.message}") from e
        except openai.OpenAIError as e:
            raise ProviderError(f"{self.service} error: {e}") from e
        try:
            return InferenceResult(parse_json(text), usage, model)
        except ValueError as e:
            raise BadOutput(f"The model did not return valid JSON: {e}", usage) from e

    def _retry_without(self, error: openai.APIStatusError, options: dict[str, tuple[str, ...]]) -> bool:
        """Drop the first optional feature the error complains about. True if one was dropped."""
        text = str(error).lower()
        for feature, words in options.items():
            if feature not in self._dropped and any(w in text for w in words):
                self._dropped.add(feature)
                return True
        return False

    def _send(self, request: InferenceRequest) -> tuple[str, Usage, str]:
        raise NotImplementedError

    def _not_an_api(self) -> ProviderError:
        return ProviderError(f"{self.config.base_url or self.service} did not answer like an OpenAI-compatible API. "
                             "Check the server address: it usually ends in /v1.")

    def _check_key(self) -> None:
        """For servers whose model list is public, so listing proves nothing about the key."""

    def list_models(self) -> list[ModelInfo]:
        try:
            self._check_key()
            found = list(self.client.models.list())
        except openai.AuthenticationError as e:
            raise ProviderError(f"{self.service} rejected the API key.") from e
        except openai.NotFoundError as e:
            raise self._not_an_api() from e
        except openai.APIConnectionError as e:
            raise ProviderError(f"Could not reach {self.config.base_url or self.service}. Is it running, and is the address right?") from e
        except openai.OpenAIError as e:
            raise ProviderError(f"Could not list models: {e}") from e
        except (AttributeError, TypeError, ValueError) as e:  # a web page instead of JSON
            raise self._not_an_api() from e
        return sorted((ModelInfo(m.id, _listed_price(m)) for m in found
                       if _sees_images(m) and not m.id.endswith(":batch")), key=lambda m: m.id)


def _sees_images(model) -> bool:
    """False only when the server says the model cannot take images and answer in text."""
    a = getattr(model, "architecture", None)
    if not isinstance(a, dict):
        return True
    return "image" in a.get("input_modalities", ["image"]) and "text" in a.get("output_modalities", ["text"])


def _listed_price(model) -> tuple[float, float] | None:
    """OpenRouter lists USD per token. Negative values mean the price varies."""
    p = getattr(model, "pricing", None)
    try:
        price = float(p["prompt"]) * 1e6, float(p["completion"]) * 1e6
    except (TypeError, KeyError, ValueError):
        return None
    return (round(price[0], 4), round(price[1], 4)) if min(price) >= 0 else None


class OpenAIProvider(_OpenAIBase):
    """OpenAI Responses API."""

    def _send(self, request):
        while True:
            detail = "high" if "original" in self._dropped else "original"
            content: list[dict] = []
            for img in request.images:
                if img.label:
                    content.append({"type": "input_text", "text": img.label})
                content.append({"type": "input_image", "image_url": _data_url(img.jpeg), "detail": detail})
            content.append({"type": "input_text", "text": request.prompt})
            effort = "none" if request.effort == "off" else request.effort
            extra = {} if "effort" in self._dropped else {"reasoning": {"effort": effort}}
            try:
                r = self.client.responses.create(
                    model=self.config.model, instructions=request.system, store=False,
                    max_output_tokens=request.max_tokens,
                    input=[{"role": "user", "content": content}],
                    text={"format": {"type": "json_schema", "name": request.stage,
                                     "strict": True, "schema": request.schema}}, **extra)
            except openai.BadRequestError as e:
                if self._retry_without(e, {"original": ("detail",), "effort": ("reasoning", "effort")}):
                    continue
                raise
            usage = Usage(r.usage.input_tokens, r.usage.output_tokens) if r.usage else Usage()
            if r.status == "incomplete":
                raise CutOff(usage)
            return r.output_text, usage, r.model


class OpenAICompatibleProvider(_OpenAIBase):
    """Any server with an OpenAI-style /chat/completions endpoint: Ollama, vLLM,
    LM Studio, llama.cpp, LiteLLM, OpenRouter and most AI gateways."""

    service = "The inference server"

    def __init__(self, config):
        super().__init__(config)
        if not self._openrouter:
            self.time_limit = 1800.0  # local models can be slow

    def default_key(self):
        return "not-needed"  # local servers ignore it, the SDK requires one

    @property
    def _openrouter(self) -> bool:
        return urlsplit(self.config.base_url).hostname == "openrouter.ai"

    def _check_key(self):
        if self._openrouter:
            self.client.get("/key", cast_to=object)

    def _send(self, request):
        import json

        while True:
            content: list[dict] = []
            for img in request.images:
                if img.label:
                    content.append({"type": "text", "text": img.label})
                content.append({"type": "image_url", "image_url": {"url": _data_url(img.jpeg)}})
            prompt, extra = request.prompt, {}
            if "json_schema" not in self._dropped:
                extra["response_format"] = {"type": "json_schema", "json_schema": {
                    "name": request.stage, "strict": True, "schema": request.schema}}
            else:
                prompt += "\n\nReply with only a JSON object that matches this schema:\n" + json.dumps(request.schema)
                if "json_object" not in self._dropped:
                    extra["response_format"] = {"type": "json_object"}
            content.append({"type": "text", "text": prompt})
            off = request.effort == "off"
            if self._openrouter:
                # Otherwise it may pick a host that silently ignores the JSON schema.
                extra["extra_body"] = {"provider": {"require_parameters": True}}
                if "effort" not in self._dropped:  # without it, some models think for minutes
                    extra["extra_body"]["reasoning"] = {"enabled": False} if off else {"effort": request.effort}
            elif self.config.reasoning and "effort" not in self._dropped:
                # Only when asked: each local server has its own switch, and the others ignore it.
                # reasoning_effort: Ollama, vLLM, LM Studio and others; enable_thinking: Qwen-style
                # templates under vLLM, SGLang and llama.cpp; think: Ollama.
                extra["extra_body"] = {"reasoning_effort": "none" if off else request.effort}
                if off:
                    extra["extra_body"].update(chat_template_kwargs={"enable_thinking": False}, think=False)
            if "usage" not in self._dropped:
                extra["stream_options"] = {"include_usage": True}
            try:
                return self._read(request, self.client.chat.completions.create(
                    model=self.config.model, max_tokens=request.max_tokens, stream=True,
                    messages=[{"role": "system", "content": request.system},
                              {"role": "user", "content": content}], **extra))
            except (openai.BadRequestError, openai.UnprocessableEntityError) as e:
                words = ("response_format", "json_schema", "schema", "json_object", "grammar", "format")
                if self._retry_without(e, {"usage": ("stream_options",), "effort": ("reasoning", "effort", "think", "chat_template"),
                                           "json_schema": words, "json_object": words}):
                    continue
                raise
            except openai.NotFoundError as e:
                # OpenRouter: the model exists, but no host offers this kind of JSON output.
                if self._openrouter and self._retry_without(e, {
                        "effort": ("parameters",), "json_schema": ("parameters",), "json_object": ("parameters",)}):
                    continue
                raise

    def _read(self, request, stream) -> tuple[str, Usage, str]:
        text, usage, model, finish, any_chunk = [], Usage(), self.config.model, None, False
        with stream:
            for chunk in stream:
                any_chunk, model = True, chunk.model or model
                if chunk.usage:
                    charged = getattr(chunk.usage, "cost", None) if self._openrouter else None
                    usage = Usage(chunk.usage.prompt_tokens or 0, chunk.usage.completion_tokens or 0,
                                  float(charged) if isinstance(charged, (int, float)) else None)
                received = 0
                for choice in chunk.choices or []:
                    finish = choice.finish_reason or finish
                    d = choice.delta
                    if d and d.content:
                        text.append(d.content)
                    thought = getattr(d, "reasoning", None) or getattr(d, "reasoning_content", None) or ""
                    received += len((d and d.content) or "") + len(thought)
                request.tick(received)
        if not any_chunk:
            raise self._not_an_api()
        if finish == "length":
            raise CutOff(usage)
        return "".join(text), usage, model
