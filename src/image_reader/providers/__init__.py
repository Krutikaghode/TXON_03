"""Vision model providers. Each one takes an image and a prompt and returns text."""

from __future__ import annotations

from image_reader.providers.base import Provider, ProviderError
from image_reader.providers.huggingface import HuggingFaceProvider
from image_reader.providers.local import LocalProvider
from image_reader.providers.openai_provider import OpenAIProvider

PROVIDERS: dict[str, type[Provider]] = {
    HuggingFaceProvider.name: HuggingFaceProvider,
    OpenAIProvider.name: OpenAIProvider,
    LocalProvider.name: LocalProvider,
}

DEFAULT_PROVIDER = HuggingFaceProvider.name


def get_provider(name: str, model: str | None = None) -> Provider:
    """Create a provider by name, reading its API key from the environment."""
    try:
        provider_cls = PROVIDERS[name]
    except KeyError:
        choices = ", ".join(sorted(PROVIDERS))
        raise ProviderError(f"Unknown provider '{name}'. Choose one of: {choices}.") from None
    return provider_cls.from_env(model=model)


__all__ = [
    "DEFAULT_PROVIDER",
    "PROVIDERS",
    "HuggingFaceProvider",
    "LocalProvider",
    "OpenAIProvider",
    "Provider",
    "ProviderError",
    "get_provider",
]
