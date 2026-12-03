from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from PIL import Image, ImageDraw, ImageFont

from image_reader.models import OCRResult, TextLine
from image_reader.ocr.base import OCREngine
from image_reader.providers.base import Provider

EXAMPLES = Path(__file__).resolve().parent.parent / "examples" / "images"
HAS_TESSERACT = shutil.which("tesseract") is not None
needs_tesseract = pytest.mark.skipif(not HAS_TESSERACT, reason="tesseract is not installed")


class FakeProvider(Provider):
    """Provider that returns canned replies instead of calling an API."""

    name = "fake"
    api_key_env = "FAKE_KEY"
    default_model = "fake-model"

    def __init__(self, reply: str = "A red house next to two trees under a blue sky.") -> None:
        super().__init__(api_key="test-key")
        self.reply = reply
        self.calls: list[tuple[tuple[int, int], str]] = []

    def ask(self, image, prompt, max_tokens=700):
        self.calls.append((image.size, prompt))
        return self.reply


class FakeEngine(OCREngine):
    name = "fake-ocr"

    def __init__(self, text: str = "HELLO\nWORLD") -> None:
        super().__init__(["en"])
        self.text = text
        self.seen: list[tuple[int, int]] = []

    def read(self, image):
        self.seen.append(image.size)
        lines = [TextLine(line, 0.9) for line in self.text.splitlines()]
        return OCRResult(text=self.text, engine=self.name, lines=lines)


@pytest.fixture
def fake_provider() -> FakeProvider:
    return FakeProvider()


@pytest.fixture
def text_image() -> Image.Image:
    image = Image.new("RGB", (800, 200), "white")
    draw = ImageDraw.Draw(image)
    draw.text((40, 60), "Hello Pillow", fill="black", font=ImageFont.load_default(64))
    return image


@pytest.fixture
def text_image_path(tmp_path, text_image) -> Path:
    path = tmp_path / "hello.png"
    text_image.save(path)
    return path


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for var in ("HF_TOKEN", "HF_MODEL", "OPENAI_API_KEY", "OPENAI_MODEL", "LOCAL_MODEL"):
        monkeypatch.delenv(var, raising=False)
    # Keep tests independent of a developer's own .env file.
    monkeypatch.setattr("image_reader.cli._load_dotenv", lambda: None)
