"""Loading, previewing and preparing images with Pillow."""

from __future__ import annotations

import base64
import io
from collections.abc import Iterable
from pathlib import Path
from typing import BinaryIO

from PIL import Image, ImageFilter, ImageOps, UnidentifiedImageError

from image_reader.models import ImageInfo

SUPPORTED_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tif", ".tiff")
# Vision APIs scale large images down anyway. Sending at most this many pixels on the
# long side keeps uploads small and fast without losing readable text.
MAX_MODEL_SIDE = 2048
# Upscale tiny images before OCR: both engines miss text that is only a few pixels high.
MIN_OCR_SIDE = 1000
PREVIEW_SIDE = 800


def load_image(
    source: str | Path | bytes | BinaryIO, name: str | None = None
) -> tuple[Image.Image, ImageInfo]:
    """Open an image from a path, raw bytes or a file object.

    The image is rotated according to its EXIF orientation (phone photos are often
    stored sideways) and converted to RGB, so every later step gets the same input.
    """
    size_bytes: int | None = None
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.is_file():
            raise FileNotFoundError(f"Image not found: {path}")
        name = name or path.name
        size_bytes = path.stat().st_size
        data: bytes | BinaryIO = path.read_bytes()
    else:
        data = source
    if isinstance(data, bytes):
        size_bytes = size_bytes or len(data)
        data = io.BytesIO(data)

    try:
        image = Image.open(data)
        image.load()
    except UnidentifiedImageError as exc:
        raise ValueError(f"{name or 'File'} is not an image Pillow can read.") from exc
    except OSError as exc:  # truncated or corrupt files
        raise ValueError(f"Could not read {name or 'image'}: {exc}") from exc

    info = ImageInfo(
        name=name or "image",
        format=image.format or "unknown",
        width=image.width,
        height=image.height,
        mode=image.mode,
        size_bytes=size_bytes,
    )
    image = ImageOps.exif_transpose(image)
    return to_rgb(image), info


def to_rgb(image: Image.Image) -> Image.Image:
    """Convert to RGB, putting transparent areas on a white background instead of black."""
    if image.mode == "RGB":
        return image
    if image.mode in ("RGBA", "LA", "P"):
        rgba = image.convert("RGBA")
        background = Image.new("RGB", rgba.size, "white")
        background.paste(rgba, mask=rgba.getchannel("A"))
        return background
    return image.convert("RGB")


def fit_within(image: Image.Image, max_side: int) -> Image.Image:
    """Return a copy no larger than max_side on its long side, keeping the aspect ratio."""
    if max(image.size) <= max_side:
        return image
    copy = image.copy()
    copy.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return copy


def preview(image: Image.Image, max_side: int = PREVIEW_SIDE) -> Image.Image:
    return fit_within(image, max_side)


def prepare_for_ocr(image: Image.Image, enhance: bool = False) -> Image.Image:
    """Upscale small images and, with enhance=True, boost contrast for faint or photographed text."""
    if max(image.size) < MIN_OCR_SIDE:
        scale = MIN_OCR_SIDE / max(image.size)
        image = image.resize(
            (round(image.width * scale), round(image.height * scale)), Image.Resampling.LANCZOS
        )
    if enhance:
        gray = ImageOps.grayscale(image)
        gray = ImageOps.autocontrast(gray, cutoff=1)
        image = gray.filter(ImageFilter.SHARPEN).convert("RGB")
    return image


def to_data_url(image: Image.Image, max_side: int = MAX_MODEL_SIDE) -> str:
    """Encode an image as a base64 data URL for the vision APIs (JPEG, or PNG for small images)."""
    image = fit_within(to_rgb(image), max_side)
    buffer = io.BytesIO()
    # PNG keeps small screenshots and text sharp, JPEG keeps large photos small.
    if image.width * image.height <= 1_000_000:
        image.save(buffer, format="PNG", optimize=True)
        mime = "image/png"
    else:
        image.save(buffer, format="JPEG", quality=90)
        mime = "image/jpeg"
    return f"data:{mime};base64,{base64.b64encode(buffer.getvalue()).decode('ascii')}"


def collect_images(paths: Iterable[str | Path]) -> list[Path]:
    """Expand files and folders into a sorted list of image files."""
    found: list[Path] = []
    for raw in paths:
        path = Path(raw)
        if path.is_dir():
            found.extend(
                sorted(p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS)
            )
        elif path.is_file():
            found.append(path)
        else:
            raise FileNotFoundError(f"No such file or folder: {path}")
    if not found:
        raise FileNotFoundError(f"No images found. Supported types: {', '.join(SUPPORTED_EXTENSIONS)}")
    return found


def format_size(size_bytes: int | None) -> str:
    if size_bytes is None:
        return "unknown size"
    if size_bytes < 1024:
        return f"{size_bytes} B"
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    return f"{size_bytes / (1024 * 1024):.1f} MB"
