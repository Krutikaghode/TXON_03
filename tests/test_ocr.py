import sys
from types import SimpleNamespace

import pytest

from image_reader.ocr import EasyOCREngine, OCRError, TesseractEngine, VisionOCREngine, get_engine
from image_reader.ocr.base import group_into_lines, to_tesseract_lang
from image_reader.ocr.tesseract_engine import lines_from_data
from tests.conftest import EXAMPLES, needs_tesseract


def _box(x, y, w, h):
    return [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]


def test_group_into_lines_orders_rows_and_words():
    boxes = [
        (_box(200, 12, 80, 30), "World", 0.8),
        (_box(10, 10, 150, 30), "Hello", 1.0),
        (_box(10, 80, 100, 30), "Second", 0.5),
        (_box(10, 200, 100, 30), "  ", 0.1),  # blank boxes are dropped
    ]
    lines = group_into_lines(boxes)
    assert [line.text for line in lines] == ["Hello World", "Second"]
    assert lines[0].confidence == 0.9


def test_lines_from_tesseract_data():
    data = {
        "text": ["", "Hello", "there", "Bye", ""],
        "conf": [-1, 90, 80, 70, -1],
        "block_num": [1, 1, 1, 2, 2],
        "par_num": [1, 1, 1, 1, 1],
        "line_num": [1, 1, 1, 1, 2],
    }
    lines = lines_from_data(data)
    assert [line.text for line in lines] == ["Hello there", "Bye"]
    assert lines[0].confidence == 0.85


@pytest.mark.parametrize("code, expected", [("en", "eng"), ("de", "deu"), ("hi", "hin"), ("eng", "eng")])
def test_tesseract_language_codes(code, expected):
    assert to_tesseract_lang(code) == expected


def test_get_engine(fake_provider):
    assert isinstance(get_engine("easyocr"), EasyOCREngine)
    assert isinstance(get_engine("tesseract", ["de"]), TesseractEngine)
    assert isinstance(get_engine("vision", provider=fake_provider), VisionOCREngine)
    with pytest.raises(OCRError, match="needs a model provider"):
        get_engine("vision")
    with pytest.raises(OCRError, match="Unknown OCR engine"):
        get_engine("magic")


def test_languages_default_to_english():
    assert EasyOCREngine([" ", ""]).languages == ["en"]
    assert EasyOCREngine([" DE "]).languages == ["de"]


def test_vision_engine(fake_provider, text_image):
    fake_provider.reply = "```\nHello Pillow\n```"
    result = VisionOCREngine(fake_provider).read(text_image)
    assert result.text == "Hello Pillow"
    assert result.engine == "vision (fake)"
    assert result.model == "fake-model"
    assert "Transcribe" in fake_provider.calls[0][1]


def test_vision_engine_no_text(fake_provider, text_image):
    fake_provider.reply = "NO_TEXT_FOUND"
    assert not VisionOCREngine(fake_provider).read(text_image).found


def test_easyocr_with_fake_module(monkeypatch, text_image):
    calls = {}

    class FakeReader:
        def __init__(self, languages, gpu, verbose):
            calls["init"] = (languages, gpu)

        def readtext(self, array):
            calls["shape"] = array.shape
            return [(_box(0, 0, 50, 20), "Hello", 0.9), (_box(60, 0, 50, 20), "Pillow", 0.7)]

    monkeypatch.setitem(sys.modules, "easyocr", SimpleNamespace(Reader=FakeReader))
    monkeypatch.setitem(
        sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
    )
    engine = EasyOCREngine(["en", "de"])
    result = engine.read(text_image)
    engine.read(text_image)  # reader is created only once
    assert result.text == "Hello Pillow"
    assert result.mean_confidence == 0.8
    assert calls["init"] == (["en", "de"], False)
    assert calls["shape"] == (200, 800, 3)


def test_easyocr_not_installed(monkeypatch, text_image):
    monkeypatch.setitem(sys.modules, "easyocr", None)  # makes the import fail
    with pytest.raises(OCRError, match=r"pip install -e \"\.\[local\]\""):
        EasyOCREngine().read(text_image)


def test_easyocr_bad_language(monkeypatch, text_image):
    def reader(*args, **kwargs):
        raise ValueError("xx is not supported")

    monkeypatch.setitem(sys.modules, "easyocr", SimpleNamespace(Reader=reader))
    monkeypatch.setitem(
        sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
    )
    with pytest.raises(OCRError, match="does not support these languages"):
        EasyOCREngine(["xx"]).read(text_image)


def test_tesseract_not_installed(monkeypatch, text_image):
    import pytesseract

    def missing(*args, **kwargs):
        raise pytesseract.TesseractNotFoundError()

    monkeypatch.setattr(pytesseract, "image_to_data", missing)
    with pytest.raises(OCRError, match="brew install tesseract"):
        TesseractEngine().read(text_image)


def test_tesseract_missing_language(monkeypatch, text_image):
    import pytesseract

    def no_lang(*args, **kwargs):
        raise pytesseract.TesseractError(1, "Failed loading language 'mar'")

    monkeypatch.setattr(pytesseract, "image_to_data", no_lang)
    with pytest.raises(OCRError, match="no language data for 'mar'"):
        TesseractEngine(["mr"]).read(text_image)


@needs_tesseract
def test_tesseract_reads_example_sign():
    from image_reader.images import load_image, prepare_for_ocr

    image, _ = load_image(EXAMPLES / "wet_floor_sign.png")
    result = TesseractEngine().read(prepare_for_ocr(image))
    assert "CAUTION" in result.text
    assert "Wet floor" in result.text
    assert result.mean_confidence > 0.8
