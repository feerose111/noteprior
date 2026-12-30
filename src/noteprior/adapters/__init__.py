"""Model adapters and the registry that maps a model config's `adapter` name to a class."""

from collections.abc import Callable
from types import MappingProxyType
from typing import Final

from ..config import ConfigError, ModelConfig
from .base import (
    Adapter,
    Answers,
    Cache,
    ChoiceQuestion,
    ModelError,
    Probabilities,
    Question,
    YesNoQuestion,
)
from .ollama_systemone import OllamaSystemOneAdapter

# Register new model families here: adapter name in the model config -> class.
ADAPTERS: Final = MappingProxyType[str, type[Adapter]](
    {
        "ollama_systemone": OllamaSystemOneAdapter,
    }
)


def make_adapter(
    model_config: ModelConfig,
    cache: Cache | None = None,
    sleep: Callable[[float], None] | None = None,
) -> Adapter:
    adapter_class = ADAPTERS.get(model_config.adapter)
    if adapter_class is None:
        raise ConfigError(f"unknown adapter {model_config.adapter!r}; known: {sorted(ADAPTERS)}")
    if sleep is None:
        return adapter_class(model_config, cache)
    return adapter_class(model_config, cache, sleep)


__all__ = [
    "ADAPTERS",
    "Adapter",
    "Answers",
    "Cache",
    "ChoiceQuestion",
    "ModelError",
    "Probabilities",
    "Question",
    "YesNoQuestion",
    "make_adapter",
]
