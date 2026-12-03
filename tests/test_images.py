import base64
import io

import pytest
from PIL import Image

from image_reader.images import (
    MAX_MODEL_SIDE,
    MIN_OCR_SIDE,
    collect_images,
    fit_within,
    format_size,
    load_image,
    prepare_for_ocr,
    to_data_url,
    to_rgb,
)


def _png_bytes(image: Image.Image, fmt: str = "PNG", **kwargs) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format=fmt, **kwargs)
    return buffer.getvalue()


def test_load_from_path(text_image_path):
    image, info = load_image(text_image_path)
    assert image.mode == "RGB"
    assert (info.name, info.format, info.width, info.height) == ("hello.png", "PNG", 800, 200)
    assert info.size_bytes == text_image_path.stat().st_size
    assert info.megapixels == 0.16


def test_load_from_bytes_needs_name():
    image, info = load_image(_png_bytes(Image.new("L", (10, 20))), name="gray.png")
    assert image.mode == "RGB"
    assert info.mode == "L"
    assert info.name == "gray.png"
    assert info.size_bytes > 0


def test_exif_orientation_is_applied():
    exif = Image.Exif()
    exif[0x0112] = 6  # rotated 90 degrees clockwise
    data = _png_bytes(Image.new("RGB", (40, 10)), "JPEG", exif=exif.tobytes())
    image, info = load_image(data, name="phone.jpg")
    assert (info.width, info.height) == (40, 10)  # as stored
    assert image.size == (10, 40)  # as it should be shown


def test_transparent_background_becomes_white():
    rgba = Image.new("RGBA", (4, 4), (255, 0, 0, 0))
    assert to_rgb(rgba).getpixel((0, 0)) == (255, 255, 255)


def test_not_an_image():
    with pytest.raises(ValueError, match="not an image"):
        load_image(b"just some text", name="notes.txt")


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_image(tmp_path / "nope.png")


def test_fit_within_keeps_aspect_ratio():
    big = Image.new("RGB", (4000, 2000))
    small = fit_within(big, 1000)
    assert small.size == (1000, 500)
    assert big.size == (4000, 2000)  # original untouched
    same = Image.new("RGB", (100, 50))
    assert fit_within(same, 1000) is same


def test_prepare_for_ocr_upscales_small_images():
    out = prepare_for_ocr(Image.new("RGB", (200, 100)))
    assert max(out.size) == MIN_OCR_SIDE
    assert out.size == (1000, 500)


def test_prepare_for_ocr_enhance_returns_rgb():
    out = prepare_for_ocr(Image.new("RGB", (1200, 600), (120, 130, 140)), enhance=True)
    assert out.mode == "RGB"
    assert out.size == (1200, 600)


def test_data_url_png_for_small_jpeg_for_large():
    small = to_data_url(Image.new("RGB", (100, 100)))
    assert small.startswith("data:image/png;base64,")
    large = to_data_url(Image.new("RGB", (5000, 2500)))
    assert large.startswith("data:image/jpeg;base64,")
    decoded = Image.open(io.BytesIO(base64.b64decode(large.split(",", 1)[1])))
    assert max(decoded.size) == MAX_MODEL_SIDE


def test_collect_images(tmp_path):
    (tmp_path / "b.PNG").write_bytes(b"x")
    (tmp_path / "a.jpg").write_bytes(b"x")
    (tmp_path / "notes.txt").write_text("x")
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "c.webp").write_bytes(b"x")
    assert [p.name for p in collect_images([tmp_path])] == ["a.jpg", "b.PNG", "c.webp"]


def test_collect_images_errors(tmp_path):
    with pytest.raises(FileNotFoundError, match="No such file"):
        collect_images([tmp_path / "missing"])
    with pytest.raises(FileNotFoundError, match="No images found"):
        collect_images([tmp_path])


@pytest.mark.parametrize(
    "size, expected", [(None, "unknown size"), (512, "512 B"), (2048, "2.0 KB"), (3 * 1024 * 1024, "3.0 MB")]
)
def test_format_size(size, expected):
    assert format_size(size) == expected
