# Copyright 2026 Andrea Marson
# SPDX-License-Identifier: Apache-2.0
from .anthropic_provider import AnthropicProvider
from .base import (BadOutput, CutOff, Image, Interrupted, Unavailable, InferenceProvider, InferenceRequest, InferenceResult,
                   ModelInfo, ProviderConfig, ProviderError, Usage)
from .openai_provider import OpenAICompatibleProvider, OpenAIProvider

PROVIDERS: dict[str, type[InferenceProvider]] = {
    "anthropic": AnthropicProvider,
    "openai": OpenAIProvider,
    "openai_compatible": OpenAICompatibleProvider,
}


def create_provider(config: ProviderConfig) -> InferenceProvider:
    if config.kind not in PROVIDERS:
        raise ProviderError(f"Unknown provider type '{config.kind}'.")
    if not config.model:
        raise ProviderError(f"Choose a model for {config.name} in Settings.")
    return PROVIDERS[config.kind](config)
