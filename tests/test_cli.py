import json

from image_reader.cli import main
from tests.conftest import EXAMPLES, needs_tesseract


def test_info_needs_nothing(capsys):
    assert main([str(EXAMPLES), "--info"]) == 0
    out = capsys.readouterr().out
    assert "receipt.png: PNG, 620 x 820 px" in out
    assert "mountain_scene.jpg: JPEG" in out


def test_missing_key_fails_early(capsys):
    assert main([str(EXAMPLES / "receipt.png"), "-t", "describe"]) == 1
    assert "HF_TOKEN" in capsys.readouterr().err


def test_bad_output_extension(capsys):
    assert main([str(EXAMPLES / "receipt.png"), "-o", "out.pdf"]) == 1
    assert "--output must end with" in capsys.readouterr().err


def test_missing_image(capsys, tmp_path):
    assert main([str(tmp_path / "nope.png")]) == 1
    assert "No such file" in capsys.readouterr().err


def test_ocr_failure_sets_exit_code(monkeypatch, capsys):
    monkeypatch.setitem(__import__("sys").modules, "easyocr", None)
    assert main([str(EXAMPLES / "receipt.png")]) == 1
    assert "EasyOCR is not installed" in capsys.readouterr().out


@needs_tesseract
def test_tesseract_end_to_end(tmp_path, capsys):
    out = tmp_path / "results.json"
    assert main([str(EXAMPLES / "receipt.png"), "-e", "tesseract", "-o", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "GREEN LEAF CAFE" in printed
    data = json.loads(out.read_text())
    assert "861.00" in data[0]["ocr"]["text"]
