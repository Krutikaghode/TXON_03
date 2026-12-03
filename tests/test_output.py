import json

import pytest

from image_reader.models import Description, ImageInfo, OCRResult, ReadResult, TextLine
from image_reader.output import format_result, render, write_results

INFO = ImageInfo(name="sign.png", format="PNG", width=900, height=500, mode="RGB", size_bytes=2048)


def _result(**kwargs) -> ReadResult:
    return ReadResult(info=INFO, **kwargs)


def test_format_result_with_text_and_description():
    result = _result(
        ocr=OCRResult(
            text="CAUTION\nWet floor",
            engine="tesseract",
            lines=[TextLine("CAUTION", 0.9), TextLine("x", 0.8)],
        ),
        description=Description(
            text="A yellow sign.", provider="openai", model="gpt-4o-mini", detail="short"
        ),
    )
    text = format_result(result)
    assert "sign.png: PNG, 900 x 500 px (0.45 MP), RGB, 2.0 KB" in text
    assert "CAUTION\nWet floor" in text
    assert "mean confidence 85%" in text
    assert "A yellow sign." in text
    assert "(provider: openai, model: gpt-4o-mini)" in text


def test_no_text_and_errors():
    text = format_result(
        _result(ocr=OCRResult(text="", engine="easyocr"), errors=["Description failed: boom"])
    )
    assert "(no text found)" in text
    assert "Error: Description failed: boom" in text


def test_render_json_and_markdown():
    results = [_result(ocr=OCRResult(text="Hi", engine="easyocr", lines=[TextLine("Hi", 0.5)]))]
    data = json.loads(render(results, ".json"))
    assert data[0]["info"]["megapixels"] == 0.45
    assert data[0]["ocr"]["mean_confidence"] == 0.5
    assert data[0]["description"] is None
    markdown = render(results, ".MD")
    assert markdown.startswith("# Image reader results")
    assert "```text\nHi\n```" in markdown
    with pytest.raises(ValueError):
        render(results, ".pdf")


def test_write_results_creates_folders(tmp_path):
    path = write_results([_result()], tmp_path / "out" / "results.txt")
    assert path.read_text(encoding="utf-8").startswith("sign.png\n========")
