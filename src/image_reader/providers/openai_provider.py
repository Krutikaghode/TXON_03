from __future__ import annotations

from PIL import Image

from image_reader.images import to_data_url
from image_reader.providers.base import Provider, ProviderError, image_message


class OpenAIProvider(Provider):
    name = "openai"
    label = "OpenAI"
    api_key_env = "OPENAI_API_KEY"
    model_env = "OPENAI_MODEL"
    default_model = "gpt-4o-mini"

    def __init__(self, api_key: str, model: str | None = None, timeout: float = 90.0) -> None:
        super().__init__(api_key, model, timeout)
        from openai import OpenAI

        self._client = OpenAI(api_key=self.api_key, timeout=self.timeout)

    def ask(self, image: Image.Image, prompt: str, max_tokens: int = 700) -> str:
        from openai import OpenAIError

        try:
            response = self._client.chat.completions.create(
                model=self.model,
                messages=image_message(prompt, to_data_url(image)),
                temperature=0.0,
                max_tokens=max_tokens,
            )
        except OpenAIError as exc:
            raise ProviderError(f"OpenAI request failed: {exc}") from exc

        content = response.choices[0].message.content if response.choices else None
        if not content:
            raise ProviderError("OpenAI returned an empty response.")
        return content
