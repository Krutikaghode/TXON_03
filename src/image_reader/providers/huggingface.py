from __future__ import annotations

from PIL import Image

from image_reader.images import to_data_url
from image_reader.providers.base import Provider, ProviderError, image_message

TOKENS_URL = "https://huggingface.co/settings/tokens"
PROVIDER_SETTINGS_URL = "https://huggingface.co/settings/inference-providers"
VISION_MODELS_URL = "https://huggingface.co/models?pipeline_tag=image-text-to-text&inference_provider=all"


class HuggingFaceProvider(Provider):
    """Uses the Hugging Face Inference Providers API, which has a free monthly credit.

    The model must accept images (an "image-text-to-text" model). The name may carry a
    routing suffix understood by the Hugging Face router, for example ``:fastest``,
    ``:cheapest`` or a provider name such as ``:nebius``.
    """

    name = "huggingface"
    label = "Hugging Face"
    api_key_env = "HF_TOKEN"
    model_env = "HF_MODEL"
    # Open-weight vision model served by several inference providers.
    default_model = "Qwen/Qwen2.5-VL-7B-Instruct"

    def __init__(self, api_key: str, model: str | None = None, timeout: float = 90.0) -> None:
        super().__init__(api_key, model, timeout)
        from huggingface_hub import InferenceClient

        self._client = InferenceClient(model=self.model, token=self.api_key, timeout=self.timeout)

    def ask(self, image: Image.Image, prompt: str, max_tokens: int = 700) -> str:
        try:
            response = self._client.chat_completion(
                messages=image_message(prompt, to_data_url(image)),
                temperature=0.0,
                max_tokens=max_tokens,
            )
        except Exception as exc:  # huggingface_hub raises several unrelated error types
            raise ProviderError(f"Hugging Face request failed: {exc}{_hint_for(exc, self.model)}") from exc

        content = response.choices[0].message.content if response.choices else None
        if not content:
            raise ProviderError(
                "Hugging Face returned an empty response. "
                f"Try another model with -m or HF_MODEL (current: {self.model})."
            )
        return content


def _hint_for(exc: Exception, model: str) -> str:
    """Return a short, actionable hint for the most common Hugging Face errors."""
    message = str(exc).lower()
    status = getattr(getattr(exc, "response", None), "status_code", None)

    if "model_not_supported" in message or "not supported by any provider" in message:
        return (
            f"\n\nHint: no inference provider you have enabled serves '{model}'.\n"
            "  - Use another vision model: set HF_MODEL in .env or pass -m, "
            "e.g. -m Qwen/Qwen2.5-VL-32B-Instruct\n"
            f"  - Vision models with a provider: {VISION_MODELS_URL}\n"
            f"  - Or enable more providers at {PROVIDER_SETTINGS_URL}"
        )
    if "image" in message and ("not support" in message or "invalid" in message):
        return (
            f"\n\nHint: '{model}' may not accept images. Use a vision (image-text-to-text) model, "
            f"see {VISION_MODELS_URL}"
        )
    if status == 403 or "sufficient permissions" in message or "403" in message:
        return (
            "\n\nHint: your token cannot call Inference Providers. A 'Read' token is not enough.\n"
            f"  Create a fine-grained token at {TOKENS_URL} with "
            "'Make calls to Inference Providers' ticked, and put it in HF_TOKEN."
        )
    if status == 401 or "401" in message or "invalid username or password" in message:
        return f"\n\nHint: HF_TOKEN is invalid or expired. Create a new one at {TOKENS_URL}."
    if status == 402 or "402" in message or "exceeded your monthly included credits" in message:
        return (
            "\n\nHint: your free Inference Providers credit for this month is used up. "
            "Wait for it to reset, or use --provider local (no token) or --provider openai."
        )
    return ""
