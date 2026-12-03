"""Prompts sent to the vision models, and cleanup of their replies."""

from __future__ import annotations

import re

DETAIL_LEVELS = ("short", "detailed")
NO_TEXT_MARKER = "NO_TEXT_FOUND"

DESCRIBE_PROMPTS = {
    "short": (
        "Describe this image in one or two plain sentences: what it shows and the most important detail. "
        "Do not use markdown."
    ),
    "detailed": (
        "Describe this image in plain text for someone who cannot see it. Start with one sentence that "
        "sums it up. Then describe the main subjects, the setting, colors, layout and any notable details. "
        "If the image contains text, say briefly what kind of text it is and what it is about. "
        "Only describe what is visible and do not guess names or places that are not shown. "
        "Write short paragraphs, without markdown, headings or bullet points."
    ),
}

OCR_PROMPT = (
    "Transcribe all text visible in this image exactly as written, in reading order, keeping the line "
    "breaks. Do not translate, correct, summarize or explain anything. Return only the text, without "
    f"quotes or markdown. If there is no readable text, reply with exactly {NO_TEXT_MARKER}."
)

_FENCE = re.compile(r"^```[a-zA-Z]*\n(.*?)\n?```$", re.DOTALL)
_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)


def describe_prompt(detail: str) -> str:
    try:
        return DESCRIBE_PROMPTS[detail]
    except KeyError:
        raise ValueError(f"detail must be one of: {', '.join(DETAIL_LEVELS)}") from None


def clean_reply(text: str) -> str:
    """Remove reasoning blocks and a surrounding markdown code fence some models add."""
    text = _THINK.sub("", text).strip()
    match = _FENCE.match(text)
    if match:
        text = match.group(1).strip()
    return text


def clean_ocr_reply(text: str) -> str:
    """Clean a transcription and turn the 'no text' marker into an empty string."""
    text = clean_reply(text)
    if text.strip().strip(".").upper() == NO_TEXT_MARKER:
        return ""
    return text
