from __future__ import annotations

from abc import ABC, abstractmethod

from PIL import Image

from image_reader.models import OCRResult, TextLine


class OCRError(RuntimeError):
    """Raised when an OCR engine is missing, misconfigured or fails."""


class OCREngine(ABC):
    name: str = ""
    label: str = ""

    def __init__(self, languages: list[str] | None = None) -> None:
        self.languages = [lang.strip().lower() for lang in (languages or ["en"]) if lang.strip()] or ["en"]

    @abstractmethod
    def read(self, image: Image.Image) -> OCRResult:
        """Return the text found in the image."""


# ISO 639-1 codes (used by EasyOCR and in this app) to Tesseract's ISO 639-2 codes.
TESSERACT_LANGS = {
    "en": "eng",
    "de": "deu",
    "fr": "fra",
    "es": "spa",
    "it": "ita",
    "nl": "nld",
    "pt": "por",
    "pl": "pol",
    "sv": "swe",
    "da": "dan",
    "no": "nor",
    "fi": "fin",
    "cs": "ces",
    "tr": "tur",
    "ru": "rus",
    "hi": "hin",
    "mr": "mar",
    "ja": "jpn",
    "ko": "kor",
    "ar": "ara",
    "ch_sim": "chi_sim",
    "ch_tra": "chi_tra",
}


def to_tesseract_lang(code: str) -> str:
    """Map 'en' to 'eng' and so on. Codes Tesseract already understands pass through unchanged."""
    return TESSERACT_LANGS.get(code, code)


def group_into_lines(boxes: list[tuple[list, str, float]]) -> list[TextLine]:
    """Join EasyOCR word boxes that sit on the same row into lines, in reading order.

    EasyOCR returns one box per word or phrase as (corner points, text, confidence).
    Two boxes are on the same line when their vertical centers are closer than half
    the height of the taller one.
    """
    items = []
    for points, text, confidence in boxes:
        if not str(text).strip():
            continue
        ys = [p[1] for p in points]
        xs = [p[0] for p in points]
        top, bottom = min(ys), max(ys)
        items.append(
            {
                "x": min(xs),
                "center": (top + bottom) / 2,
                "height": bottom - top,
                "text": str(text).strip(),
                "conf": float(confidence),
            }
        )
    items.sort(key=lambda item: (item["center"], item["x"]))

    rows: list[list[dict]] = []
    for item in items:
        if rows:
            row = rows[-1]
            center = sum(i["center"] for i in row) / len(row)
            height = max(max(i["height"] for i in row), item["height"])
            if abs(item["center"] - center) < height / 2:
                row.append(item)
                continue
        rows.append([item])

    lines = []
    for row in rows:
        row.sort(key=lambda item: item["x"])
        text = " ".join(item["text"] for item in row)
        confidence = round(sum(item["conf"] for item in row) / len(row), 3)
        lines.append(TextLine(text=text, confidence=confidence))
    return lines
