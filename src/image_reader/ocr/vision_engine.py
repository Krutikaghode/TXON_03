"""Read text with a vision model instead of a classic OCR engine.

Vision models handle handwriting, curved text and busy photos better than EasyOCR or
Tesseract, but they cost credit (except the local one) and can occasionally "fix" or
invent words. They report no confidence scores.
"""

from __future__ import annotations

from PIL import Image

from image_reader.models import OCRResult
from image_reader.ocr.base import OCREngine
from image_reader.prompts import OCR_PROMPT, clean_ocr_reply
from image_reader.providers.base import Provider


class VisionOCREngine(OCREngine):
    name = "vision"
    label = "Vision model (uses the selected provider)"

    def __init__(self, provider: Provider, languages: list[str] | None = None) -> None:
        super().__init__(languages)
        self.provider = provider

    def read(self, image: Image.Image) -> OCRResult:
        reply = self.provider.ask(image, OCR_PROMPT, max_tokens=1500)
        return OCRResult(
            text=clean_ocr_reply(reply),
            engine=f"{self.name} ({self.provider.name})",
            model=self.provider.model,
        )
