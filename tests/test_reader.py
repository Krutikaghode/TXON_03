import pytest
from PIL import Image

from image_reader.models import ImageInfo
from image_reader.providers import ProviderError
from image_reader.reader import ImageReader, Settings, describe
from tests.conftest import FakeEngine, FakeProvider

INFO = ImageInfo(name="x.png", format="PNG", width=200, height=100, mode="RGB", size_bytes=10)
IMAGE = Image.new("RGB", (200, 100), "white")


def _reader(settings: Settings, provider=None, engine=None) -> ImageReader:
    reader = ImageReader(settings)
    reader._provider = provider
    reader._engine = engine
    return reader


def test_settings_validation():
    with pytest.raises(ValueError, match="task"):
        Settings(task="translate")
    with pytest.raises(ValueError, match="detail"):
        Settings(detail="huge")


@pytest.mark.parametrize(
    "task, engine, needs",
    [
        ("ocr", "easyocr", False),
        ("ocr", "vision", True),
        ("describe", "easyocr", True),
        ("both", "tesseract", True),
    ],
)
def test_needs_provider(task, engine, needs):
    assert Settings(task=task, engine=engine).needs_provider is needs


def test_read_both(fake_provider):
    engine = FakeEngine()
    result = _reader(Settings(task="both", detail="short"), fake_provider, engine).read(IMAGE, INFO)
    assert result.ocr.text == "HELLO\nWORLD"
    assert result.description.text.startswith("A red house")
    assert result.description.detail == "short"
    assert result.errors == []
    assert engine.seen == [(1000, 500)]  # small image upscaled for OCR
    assert fake_provider.calls[0][0] == (200, 100)  # model gets the original


def test_ocr_only_never_touches_provider():
    reader = _reader(Settings(task="ocr"), provider=None, engine=FakeEngine())
    result = reader.read(IMAGE, INFO)
    assert result.ocr.found
    assert result.description is None


def test_vision_engine_uses_provider_and_original_image(fake_provider):
    fake_provider.reply = "SALE 50%"
    reader = _reader(Settings(task="ocr", engine="vision"), provider=fake_provider)
    result = reader.read(IMAGE, INFO)
    assert result.ocr.text == "SALE 50%"
    assert fake_provider.calls[0][0] == (200, 100)


def test_missing_key_is_reported_and_ocr_still_runs():
    result = _reader(Settings(task="both"), engine=FakeEngine()).read(IMAGE, INFO)  # no HF_TOKEN
    assert result.ocr.found
    assert result.description is None
    assert len(result.errors) == 1
    assert "Description failed" in result.errors[0]
    assert "HF_TOKEN" in result.errors[0]


def test_empty_description_is_an_error():
    with pytest.raises(ProviderError, match="empty description"):
        describe(IMAGE, FakeProvider(reply="   "))
