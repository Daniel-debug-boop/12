from __future__ import annotations

from aivoice.config import LlmConfig
from aivoice.stages.llm import Rewriter, rewrite_preserves_content


def test_rewrite_prompt_preserves_punctuation_cues():
    system = Rewriter(LlmConfig())._messages("Wait... really?!", "rewrite", None)[0]["content"]

    assert "Do not omit, add, summarize or shorten" in system
    assert "Preserve greetings and forms of address." in system
    assert "commas" in system
    assert "ellipses" in system
    assert "exclamation marks" in system
    assert "question marks" in system


def test_translation_prompt_preserves_punctuation_cues():
    system = Rewriter(LlmConfig())._messages("Wait... really?!", "translate", "Urdu")[0]["content"]

    assert "Translate every clause" in system
    assert "ellipses" in system
    assert "question marks" in system


def test_rewrite_content_guard_rejects_dropped_opening_clause():
    source = (
        "And so, my fellow Americans, ask not what your country can do for you, "
        "ask what you can do for your country."
    )
    rewrite = "Do not ask what your country can do for you, ask what you can do for your country."

    assert not rewrite_preserves_content(source, rewrite)


def test_rewrite_content_guard_allows_punctuation_and_small_grammar_edits():
    source = "I has went to the store, and then I come back."
    rewrite = "I went to the store, and then I came back."

    assert rewrite_preserves_content(source, rewrite)
