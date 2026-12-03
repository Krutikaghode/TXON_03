"""EasyOCR: a free deep-learning OCR engine that runs on your machine.

The first run downloads its detection and recognition models (about 100 MB) into
~/.EasyOCR. After that it works offline.
"""

from __future__ import annotations

import logging
import sys
import warnings
from typing import Any

from PIL import Image

from image_reader.models import OCRResult
from image_reader.ocr.base import OCREngine, OCRError, group_into_lines

INSTALL_HINT = 'EasyOCR is not installed. Install it with: pip install -e ".[local]"'


class EasyOCREngine(OCREngine):
    name = "easyocr"
    label = "EasyOCR (local, free)"

    def __init__(self, languages: list[str] | None = None) -> None:
        super().__init__(languages)
        self._reader: Any = None

    def read(self, image: Image.Image) -> OCRResult:
        reader = self._load()
        import numpy as np

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                boxes = reader.readtext(np.asarray(image.convert("RGB")))
        except Exception as exc:
            raise OCRError(f"EasyOCR failed to read the image: {exc}") from exc
        lines = group_into_lines(boxes)
        return OCRResult(text="\n".join(line.text for line in lines), engine=self.name, lines=lines)

    def _load(self) -> Any:
        if self._reader is not None:
            return self._reader
        try:
            import easyocr
            import torch
        except ImportError as exc:
            raise OCRError(INSTALL_HINT) from exc

        # EasyOCR's own GPU check only knows CUDA. On Apple Silicon the CPU is fast enough
        # for single images and avoids operations mps does not support.
        gpu = torch.cuda.is_available()
        verbose = logging.getLogger("image_reader").isEnabledFor(logging.DEBUG)
        print(f"Loading EasyOCR ({', '.join(self.languages)}).", file=sys.stderr)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self._reader = easyocr.Reader(self.languages, gpu=gpu, verbose=verbose)
        except ValueError as exc:  # unknown language code
            raise OCRError(
                f"EasyOCR does not support these languages: {exc}\n"
                "Hint: use codes such as en, de, fr, es, hi. "
                "Some languages can only be combined with English."
            ) from exc
        except Exception as exc:  # usually the first-run model download
            raise OCRError(
                f"Could not load EasyOCR: {exc}\n"
                "Hint: the first run downloads about 100 MB of models. Check your connection and try again."
            ) from exc
        return self._reader
