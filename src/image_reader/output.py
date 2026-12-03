"""Terminal formatting and saving results as .txt, .md or .json."""

from __future__ import annotations

import json
from pathlib import Path

from image_reader.images import format_size
from image_reader.models import ImageInfo, ReadResult

SUPPORTED_OUTPUTS = (".txt", ".md", ".json")
NO_TEXT = "(no text found)"


def format_info(info: ImageInfo) -> str:
    return (
        f"{info.name}: {info.format}, {info.width} x {info.height} px ({info.megapixels} MP), "
        f"{info.mode}, {format_size(info.size_bytes)}"
    )


def format_result(result: ReadResult) -> str:
    """Plain text for the terminal and .txt files."""
    parts = [_heading(result.info.name, "=")]
    parts.append(format_info(result.info))
    if result.ocr is not None:
        confidence = result.ocr.mean_confidence
        meta = f"engine: {result.ocr.engine}"
        if confidence is not None:
            meta += f", mean confidence {confidence:.0%}"
        parts += ["", _heading("TEXT", "-"), result.ocr.text if result.ocr.found else NO_TEXT, f"({meta})"]
    if result.description is not None:
        d = result.description
        parts += ["", _heading("DESCRIPTION", "-"), d.text, f"(provider: {d.provider}, model: {d.model})"]
    for error in result.errors:
        parts += ["", f"Error: {error}"]
    return "\n".join(parts) + "\n"


def format_markdown(result: ReadResult) -> str:
    parts = [f"## {result.info.name}", "", f"_{format_info(result.info)}_"]
    if result.ocr is not None:
        parts += ["", f"### Text ({result.ocr.engine})", ""]
        parts.append(f"```text\n{result.ocr.text}\n```" if result.ocr.found else NO_TEXT)
    if result.description is not None:
        d = result.description
        parts += ["", f"### Description ({d.provider}, {d.model})", "", d.text]
    for error in result.errors:
        parts += ["", f"> **Error:** {error}"]
    return "\n".join(parts) + "\n"


def render(results: list[ReadResult], suffix: str) -> str:
    """Render results in the format matching a file extension."""
    suffix = suffix.lower()
    if suffix == ".json":
        return json.dumps([r.to_dict() for r in results], indent=2, ensure_ascii=False) + "\n"
    if suffix == ".md":
        return "# Image reader results\n\n" + "\n".join(format_markdown(r) for r in results)
    if suffix == ".txt":
        return "\n".join(format_result(r) for r in results)
    raise ValueError(f"Output must end with one of: {', '.join(SUPPORTED_OUTPUTS)}")


def write_results(results: list[ReadResult], path: str | Path) -> Path:
    path = Path(path)
    content = render(results, path.suffix)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def _heading(text: str, char: str) -> str:
    return f"{text}\n{char * len(text)}"
