from pathlib import Path

from streamlit.testing.v1 import AppTest

from tests.conftest import needs_tesseract

APP = str(Path(__file__).resolve().parent.parent / "src" / "image_reader" / "app.py")


def _app() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    assert not at.exception
    return at


def test_app_renders_with_examples():
    at = _app()
    assert at.title[0].value == "Image Description & OCR Reader"
    assert at.checkbox[0].value is True  # example images are used when nothing is uploaded
    assert at.button[0].label == "Read 3 image(s)"
    previews = [c.value for c in at.caption if " px · " in c.value]
    assert previews[1] == "PNG · 620 × 820 px · RGB · 39.0 KB"
    assert len(previews) == 3


def test_app_warns_about_missing_token():
    at = _app()
    assert any("HF_TOKEN is not set" in w.value for w in at.sidebar.warning)


def test_app_without_examples_asks_for_upload():
    at = _app()
    at.checkbox[0].uncheck().run()
    assert "Upload one or more images" in at.info[0].value


@needs_tesseract
def test_app_extracts_text_with_tesseract():
    at = _app()
    at.sidebar.radio[0].set_value("ocr").run()
    at.sidebar.selectbox[0].set_value("tesseract").run()
    at.button[0].click().run()
    assert not at.exception
    texts = [code.value for code in at.code]
    assert any("CAUTION" in t for t in texts)
    assert any("GREEN LEAF CAFE" in t for t in texts)
    assert [b.label for b in at.get("download_button")] == ["Download .txt", "Download .md", "Download .json"]
