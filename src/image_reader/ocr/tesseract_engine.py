"""Tesseract: the classic open-source OCR engine, called through pytesseract.

Fast and good on clean scans and screenshots. It needs the tesseract program:
``brew install tesseract`` on macOS, ``sudo apt install tesseract-ocr`` on Ubuntu.
Extra languages on macOS: ``brew install tesseract-lang``.
"""

from __future__ import annotations

from PIL import Image

from image_reader.models import OCRResult, TextLine
from image_reader.ocr.base import OCREngine, OCRError, to_tesseract_lang

NOT_INSTALLED_HINT = (
    "Tesseract is not installed or not on your PATH.\n"
    "Hint: macOS: brew install tesseract   Ubuntu: sudo apt install tesseract-ocr\n"
    '  Or use the EasyOCR engine instead (pip install -e ".[local]").'
)


class TesseractEngine(OCREngine):
    name = "tesseract"
    label = "Tesseract (local, free)"

    def read(self, image: Image.Image) -> OCRResult:
        try:
            import pytesseract
        except ImportError as exc:
            raise OCRError("pytesseract is not installed. Run: pip install -e .") from exc

        lang = "+".join(to_tesseract_lang(code) for code in self.languages)
        try:
            data = pytesseract.image_to_data(image, lang=lang, output_type=pytesseract.Output.DICT)
        except pytesseract.TesseractNotFoundError as exc:
            raise OCRError(NOT_INSTALLED_HINT) from exc
        except pytesseract.TesseractError as exc:
            message = str(exc)
            if "Failed loading language" in message or "Error opening data file" in message:
                raise OCRError(
                    f"Tesseract has no language data for '{lang}'.\n"
                    "Hint: macOS: brew install tesseract-lang   "
                    "Ubuntu: sudo apt install tesseract-ocr-<lang>, e.g. tesseract-ocr-deu"
                ) from exc
            raise OCRError(f"Tesseract failed to read the image: {message}") from exc

        lines = lines_from_data(data)
        return OCRResult(text="\n".join(line.text for line in lines), engine=self.name, lines=lines)


def lines_from_data(data: dict[str, list]) -> list[TextLine]:
    """Build lines from pytesseract's image_to_data output, with the mean word confidence per line."""
    rows: dict[tuple[int, int, int], list[tuple[str, float]]] = {}
    for i, word in enumerate(data.get("text", [])):
        word = str(word).strip()
        if not word:
            continue
        key = (int(data["block_num"][i]), int(data["par_num"][i]), int(data["line_num"][i]))
        rows.setdefault(key, []).append((word, float(data["conf"][i])))

    lines = []
    for key in sorted(rows):
        words = rows[key]
        scores = [conf for _, conf in words if conf >= 0]  # -1 means "no score"
        confidence = round(sum(scores) / len(scores) / 100, 3) if scores else None
        lines.append(TextLine(text=" ".join(word for word, _ in words), confidence=confidence))
    return lines
