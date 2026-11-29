"""Streaming chunker: correctness of boundaries and latency behaviour."""

from __future__ import annotations

import pytest

from aivoice.text.chunker import SentenceChunker, split_text


def test_splits_two_sentences():
    out = split_text("Hello there. How are you?", min_chars=1)
    assert out == ["Hello there.", "How are you?"]


def test_does_not_split_decimals():
    out = split_text("The price is 3.14 dollars. Thanks.", min_chars=1)
    assert out[0] == "The price is 3.14 dollars."


def test_does_not_split_abbreviations():
    out = split_text("Dr. Smith arrived. He sat down.", min_chars=1)
    assert out[0].startswith("Dr. Smith arrived.")


def test_does_not_split_initials():
    out = split_text("J. K. Rowling wrote it. It sold well.", min_chars=1)
    assert out[0] == "J. K. Rowling wrote it."


def test_streaming_matches_batch():
    text = "We need to check the cluster, then deploy. Also the price is 4,500 rupees, right? Yes."
    batch = split_text(text, min_chars=10, max_chars=60)
    ch = SentenceChunker(min_chars=10, max_chars=60)
    streamed: list[str] = []
    for word in text.split(" "):
        streamed.extend(ch.feed(word + " "))
    streamed.extend(ch.flush())
    assert streamed == batch


def test_first_chunk_can_be_short_for_latency():
    ch = SentenceChunker(min_chars=30, max_chars=110, first_min_chars=10)
    out = ch.feed("Yes, that works for me. Let us proceed with the plan.")
    assert out and len(out[0]) < 30


def test_hard_max_respected():
    text = "word " * 400
    out = split_text(text, min_chars=10, max_chars=60, hard_max=100)
    assert all(len(c) <= 100 for c in out)
    assert "".join(out).replace(" ", "") == text.replace(" ", "")


def test_urdu_and_devanagari_terminals():
    ur = "یہ ایک ٹیسٹ ہے۔ یہ دوسرا جملہ ہے۔"
    out = split_text(ur, min_chars=1)
    assert len(out) == 2
    hi = "यह एक परीक्षण है। यह दूसरा वाक्य है।"
    assert len(split_text(hi, min_chars=1)) == 2


def test_markdown_bullets_are_stripped():
    out = split_text("- First point. - Second point.", min_chars=1)
    assert out[0] == "First point."


def test_empty_input():
    assert split_text("") == []
    assert SentenceChunker().flush() == []


def test_invalid_config():
    with pytest.raises(ValueError):
        SentenceChunker(min_chars=50, max_chars=10)
