"""Glue between images, OCR engines and vision providers. Used by both the CLI and the web app."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

from PIL import Image

from image_reader.images import prepare_for_ocr
from image_reader.models import Description, ImageInfo, ReadResult
from image_reader.ocr import DEFAULT_ENGINE, OCREngine, OCRError, get_engine
from image_reader.prompts import DETAIL_LEVELS, clean_reply, describe_prompt
from image_reader.providers import DEFAULT_PROVIDER, Provider, ProviderError, get_provider

logger = logging.getLogger("image_reader")

TASKS = ("ocr", "describe", "both")
TASK_LABELS = {"ocr": "Extract text", "describe": "Describe image", "both": "Extract text and describe"}


@dataclass
class Settings:
    task: str = "both"
    engine: str = DEFAULT_ENGINE
    languages: list[str] = field(default_factory=lambda: ["en"])
    provider: str = DEFAULT_PROVIDER
    model: str | None = None
    detail: str = "detailed"
    enhance: bool = False

    def __post_init__(self) -> None:
        if self.task not in TASKS:
            raise ValueError(f"task must be one of: {', '.join(TASKS)}")
        if self.detail not in DETAIL_LEVELS:
            raise ValueError(f"detail must be one of: {', '.join(DETAIL_LEVELS)}")

    @property
    def wants_text(self) -> bool:
        return self.task in ("ocr", "both")

    @property
    def wants_description(self) -> bool:
        return self.task in ("describe", "both")

    @property
    def needs_provider(self) -> bool:
        return self.wants_description or (self.wants_text and self.engine == "vision")


class ImageReader:
    """Reads images with one set of settings. Engines and models are created once and reused."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._provider: Provider | None = None
        self._engine: OCREngine | None = None

    @property
    def provider(self) -> Provider:
        if self._provider is None:
            self._provider = get_provider(self.settings.provider, model=self.settings.model)
            logger.debug("Using provider=%s model=%s", self._provider.name, self._provider.model)
        return self._provider

    @property
    def engine(self) -> OCREngine:
        if self._engine is None:
            provider = self.provider if self.settings.engine == "vision" else None
            self._engine = get_engine(self.settings.engine, self.settings.languages, provider)
        return self._engine

    def read(self, image: Image.Image, info: ImageInfo) -> ReadResult:
        """Run the selected steps. A failing step is recorded in result.errors; the other still runs."""
        start = time.perf_counter()
        result = ReadResult(info=info)

        if self.settings.wants_text:
            try:
                ocr_input = image
                if self.settings.engine != "vision":
                    ocr_input = prepare_for_ocr(image, enhance=self.settings.enhance)
                result.ocr = self.engine.read(ocr_input)
            except (OCRError, ProviderError) as exc:
                result.errors.append(f"Text extraction failed: {exc}")

        if self.settings.wants_description:
            try:
                result.description = describe(image, self.provider, self.settings.detail)
            except ProviderError as exc:
                result.errors.append(f"Description failed: {exc}")

        result.seconds = round(time.perf_counter() - start, 2)
        return result


def describe(image: Image.Image, provider: Provider, detail: str = "detailed") -> Description:
    reply = clean_reply(provider.ask(image, describe_prompt(detail)))
    if not reply:
        raise ProviderError(f"{provider.name} returned an empty description.")
    return Description(text=reply, provider=provider.name, model=provider.model, detail=detail)
