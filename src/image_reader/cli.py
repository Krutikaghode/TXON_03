"""Command line entry point: imgread."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from image_reader import __version__
from image_reader.images import collect_images, load_image
from image_reader.ocr import DEFAULT_ENGINE, ENGINES
from image_reader.output import SUPPORTED_OUTPUTS, format_info, format_result, write_results
from image_reader.prompts import DETAIL_LEVELS
from image_reader.providers import DEFAULT_PROVIDER, PROVIDERS, ProviderError
from image_reader.reader import TASKS, ImageReader, Settings

logger = logging.getLogger("image_reader")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="imgread",
        description="Extract text from images and describe what they show.",
        epilog="Start the web app with: imgread-app",
    )
    parser.add_argument("images", nargs="+", help="image files or folders of images")
    parser.add_argument(
        "-t",
        "--task",
        choices=TASKS,
        default="ocr",
        help="ocr: extract text, describe: describe the image, both (default: ocr)",
    )
    parser.add_argument(
        "-e",
        "--engine",
        choices=ENGINES,
        default=DEFAULT_ENGINE,
        help=f"OCR engine (default: {DEFAULT_ENGINE}). 'vision' reads text with the --provider model",
    )
    parser.add_argument(
        "-l",
        "--lang",
        action="append",
        help="language of the text, e.g. en, de, hi (repeat for several, default: en)",
    )
    parser.add_argument(
        "--enhance", action="store_true", help="grayscale, auto-contrast and sharpen before OCR"
    )
    parser.add_argument(
        "-p",
        "--provider",
        choices=sorted(PROVIDERS),
        default=DEFAULT_PROVIDER,
        help=f"vision model provider for descriptions (default: {DEFAULT_PROVIDER})",
    )
    parser.add_argument("-m", "--model", help="override the provider's default model")
    parser.add_argument(
        "-d",
        "--detail",
        choices=DETAIL_LEVELS,
        default="detailed",
        help="description length (default: detailed)",
    )
    parser.add_argument(
        "-i", "--info", action="store_true", help="only show image details (no OCR, no model, no key)"
    )
    parser.add_argument("-o", "--output", help="save the results to a file (.txt, .md or .json)")
    parser.add_argument("-v", "--verbose", action="store_true", help="show debug logging")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    logger.setLevel(logging.DEBUG if args.verbose else logging.WARNING)
    _load_dotenv()

    try:
        if args.output and Path(args.output).suffix.lower() not in SUPPORTED_OUTPUTS:
            raise ValueError(f"--output must end with one of: {', '.join(SUPPORTED_OUTPUTS)}")
        paths = collect_images(args.images)

        if args.info:
            for path in paths:
                _, info = load_image(path)
                print(format_info(info))
            return 0

        settings = Settings(
            task=args.task,
            engine=args.engine,
            languages=args.lang or ["en"],
            provider=args.provider,
            model=args.model,
            detail=args.detail,
            enhance=args.enhance,
        )
        reader = ImageReader(settings)
        if settings.needs_provider:
            _ = reader.provider  # fail early on a missing key, before any OCR work

        results = []
        for path in paths:
            image, info = load_image(path)
            result = reader.read(image, info)
            results.append(result)
            print(format_result(result))
    except (ValueError, FileNotFoundError, ProviderError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nCancelled.", file=sys.stderr)
        return 130

    if args.output:
        path = write_results(results, args.output)
        print(f"Saved {len(results)} result(s) to {path}", file=sys.stderr)
    return 1 if all(r.errors for r in results) else 0


def _load_dotenv() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:  # optional at runtime
        return
    load_dotenv()


if __name__ == "__main__":
    raise SystemExit(main())
