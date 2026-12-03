import pytest

from image_reader.prompts import NO_TEXT_MARKER, clean_ocr_reply, clean_reply, describe_prompt


def test_describe_prompt_levels():
    assert "one or two" in describe_prompt("short")
    assert "cannot see it" in describe_prompt("detailed")
    with pytest.raises(ValueError):
        describe_prompt("epic")


def test_clean_reply_strips_code_fence_and_thinking():
    assert clean_reply("```text\nLine 1\nLine 2\n```") == "Line 1\nLine 2"
    assert clean_reply("<think>hmm</think>\nA cat.") == "A cat."
    assert clean_reply("  plain  ") == "plain"


@pytest.mark.parametrize("reply", [NO_TEXT_MARKER, "no_text_found.", f"```\n{NO_TEXT_MARKER}\n```"])
def test_no_text_marker_becomes_empty(reply):
    assert clean_ocr_reply(reply) == ""


def test_ocr_reply_kept():
    assert clean_ocr_reply("OPEN 24/7") == "OPEN 24/7"
