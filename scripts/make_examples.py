"""Create the example images in examples/images with Pillow.

Run from the project folder: python scripts/make_examples.py
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).resolve().parent.parent / "examples" / "images"
FONT_PATHS = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "C:/Windows/Fonts/arial.ttf",
]
MONO_PATHS = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/System/Library/Fonts/Supplemental/Courier New.ttf",
    "C:/Windows/Fonts/cour.ttf",
]


def font(size: int, mono: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in MONO_PATHS if mono else FONT_PATHS:
        if Path(path).is_file():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size)


def receipt() -> Image.Image:
    image = Image.new("RGB", (620, 820), "white")
    draw = ImageDraw.Draw(image)
    lines = [
        ("GREEN LEAF CAFE", 40, True),
        ("12 Market Street, Pune", 24, False),
        ("Date: 2026-11-28   Time: 09:42", 24, False),
        ("", 18, False),
        ("Cappuccino          2 x 180.00", 26, False),
        ("Masala Chai         1 x  90.00", 26, False),
        ("Veg Sandwich        1 x 220.00", 26, False),
        ("Blueberry Muffin    1 x 150.00", 26, False),
        ("", 18, False),
        ("Subtotal                820.00", 26, False),
        ("GST 5%                   41.00", 26, False),
        ("TOTAL                   861.00", 32, True),
        ("", 18, False),
        ("Paid by card. Thank you!", 24, False),
    ]
    y = 40
    for text, size, bold in lines:
        f = font(size, mono=not bold)
        width = draw.textlength(text, font=f)
        x = (image.width - width) / 2 if bold or "Thank" in text or "Street" in text or "Date" in text else 40
        draw.text((x, y), text, fill="black", font=f)
        y += size + 22
    draw.line([(40, y), (580, y)], fill="black", width=2)
    return image


def notice() -> Image.Image:
    image = Image.new("RGB", (900, 500), (255, 214, 0))
    draw = ImageDraw.Draw(image)
    draw.rectangle([20, 20, 880, 480], outline="black", width=10)
    draw.text((450, 120), "CAUTION", fill="black", font=font(110), anchor="mm")
    draw.text((450, 260), "Wet floor", fill="black", font=font(70), anchor="mm")
    draw.text((450, 370), "Please use the side entrance", fill="black", font=font(44), anchor="mm")
    return image


def scene() -> Image.Image:
    """A simple drawn landscape without any text, to try the description feature."""
    image = Image.new("RGB", (960, 640), (135, 200, 245))
    draw = ImageDraw.Draw(image)
    draw.ellipse([760, 60, 880, 180], fill=(255, 220, 60))  # sun
    draw.polygon([(0, 420), (260, 200), (520, 420)], fill=(110, 120, 135))  # mountains
    draw.polygon([(300, 420), (600, 160), (900, 420)], fill=(90, 100, 115))
    draw.polygon([(520, 230), (600, 160), (680, 230)], fill="white")  # snow cap
    draw.rectangle([0, 420, 960, 640], fill=(80, 170, 80))  # meadow
    draw.polygon([(380, 640), (470, 420), (500, 420), (620, 640)], fill=(150, 120, 80))  # path
    draw.rectangle([120, 380, 300, 520], fill=(200, 60, 50))  # house
    draw.polygon([(100, 380), (210, 300), (320, 380)], fill=(110, 60, 40))
    draw.rectangle([190, 450, 230, 520], fill=(90, 50, 30))
    draw.rectangle([140, 410, 175, 440], fill=(250, 240, 180))
    for x in (720, 820):  # trees
        draw.rectangle([x - 10, 440, x + 10, 520], fill=(100, 70, 40))
        draw.ellipse([x - 55, 340, x + 55, 460], fill=(40, 120, 50))
    return image


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    receipt().save(OUT / "receipt.png", optimize=True)
    notice().save(OUT / "wet_floor_sign.png", optimize=True)
    scene().save(OUT / "mountain_scene.jpg", quality=88)
    print(f"Wrote example images to {OUT}")


if __name__ == "__main__":
    main()
