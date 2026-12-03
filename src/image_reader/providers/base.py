from __future__ import annotations

import os
from abc import ABC, abstractmethod

from PIL import Image


class ProviderError(RuntimeError):
    """Raised for missing keys, missing packages, network failures or bad API responses."""


class Provider(ABC):
    """Common interface for the vision model backends: an image and a prompt in, text out."""

    name: str = ""
    label: str = ""
    api_key_env: str = ""
    model_env: str = ""
    default_model: str = ""
    requires_api_key: bool = True

    def __init__(self, api_key: str = "", model: str | None = None, timeout: float = 90.0) -> None:
        if self.requires_api_key and not api_key:
            raise ProviderError(
                f"No API key for {self.name}. Set {self.api_key_env} in your environment or .env file, "
                "or use the local provider (--provider local), which needs no key."
            )
        self.api_key = api_key
        self.model = model or self.default_model
        self.timeout = timeout

    @classmethod
    def from_env(cls, model: str | None = None) -> Provider:
        api_key = os.getenv(cls.api_key_env, "").strip() if cls.api_key_env else ""
        model = model or os.getenv(cls.model_env, "").strip() or None
        return cls(api_key=api_key, model=model)

    @classmethod
    def has_key(cls) -> bool:
        return not cls.requires_api_key or bool(os.getenv(cls.api_key_env, "").strip())

    @abstractmethod
    def ask(self, image: Image.Image, prompt: str, max_tokens: int = 700) -> str:
        """Send one image with an instruction and return the model's reply."""


def image_message(prompt: str, data_url: str) -> list[dict]:
    """One user message with text and an image, in the OpenAI chat format (also used by Hugging Face)."""
    return [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": data_url}},
            ],
        }
    ]
