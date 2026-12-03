"""OCR engines: EasyOCR and Tesseract run locally, the vision engine uses a model provider."""

from __future__ import annotations

from image_reader.ocr.base import OCREngine, OCRError
from image_reader.ocr.easyocr_engine import EasyOCREngine
from image_reader.ocr.tesseract_engine import TesseractEngine
from image_reader.ocr.vision_engine import VisionOCREngine
from image_reader.providers.base import Provider

ENGINES = ("easyocr", "tesseract", "vision")
DEFAULT_ENGINE = "easyocr"
ENGINE_LABELS = {
    EasyOCREngine.name: EasyOCREngine.label,
    TesseractEngine.name: TesseractEngine.label,
    VisionOCREngine.name: VisionOCREngine.label,
}


def get_engine(name: str, languages: list[str] | None = None, provider: Provider | None = None) -> OCREngine:
    if name == EasyOCREngine.name:
        return EasyOCREngine(languages)
    if name == TesseractEngine.name:
        return TesseractEngine(languages)
    if name == VisionOCREngine.name:
        if provider is None:
            raise OCRError("The vision OCR engine needs a model provider.")
        return VisionOCREngine(provider, languages)
    raise OCRError(f"Unknown OCR engine '{name}'. Choose one of: {', '.join(ENGINES)}.")


__all__ = [
    "DEFAULT_ENGINE",
    "ENGINES",
    "ENGINE_LABELS",
    "EasyOCREngine",
    "OCREngine",
    "OCRError",
    "TesseractEngine",
    "VisionOCREngine",
    "get_engine",
]
