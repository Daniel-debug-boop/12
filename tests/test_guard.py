"""Fast-skip guard behaviour and speed."""

from __future__ import annotations

import time

from aivoice.text.guard import Action, decide, is_filler, looks_grammatical, normalize


def test_fillers_are_dropped():
    for t in ["um", "uh, um", "hmm...", "you know, like", "   ", "!!!" ]:
        assert decide(t).action is Action.DROP, t


def test_short_answers_skip_llm():
    for t in ["yes", "okay", "hold on", "one sec", "thank you", "no problem"]:
        assert decide(t).action is Action.SKIP_LLM, t


def test_grammatical_sentence_skips_llm():
    d = decide("The quarterly review is scheduled for Tuesday at four thirty.")
    assert d.action is Action.SKIP_LLM
    assert d.reason == "already-grammatical"


def test_translate_mode_never_fast_skips():
    """A grammatical sentence still has to be translated."""
    text = "The price is 4500 rupees and delivery is tomorrow."
    assert decide(text).action is not Action.REWRITE
    forced = decide(text, force_rewrite=True)
    assert forced.action is Action.REWRITE
    assert forced.reason == "translate-mode"


def test_broken_grammar_calls_llm():
    for t in [
        "i has went to the market yesterday",
        "he are going to the office tomorrow",
        "I go to work every day, but my brother go only on Monday.",
        "we need to check the cluster before deploy and also the price is 4500 rupees",
    ]:
        assert decide(t).action is Action.REWRITE, t


def test_lowercase_i_is_not_grammatical():
    assert not looks_grammatical("i think this is fine.")


def test_doubled_word_is_not_grammatical():
    assert not looks_grammatical("We need to to check the cluster.")


def test_dangling_conjunction_is_not_grammatical():
    assert not looks_grammatical("We need to check the cluster and.")


def test_filler_detection():
    assert is_filler("um, uh")
    assert not is_filler("um, let us start")


def test_normalize_collapses_whitespace():
    assert normalize("  hello   world  . ") == "hello world."


def test_decision_is_fast():
    text = "i has went to the market yesterday and the price is 4500 rupees"
    n = 2000
    t0 = time.perf_counter()
    for _ in range(n):
        decide(text)
    per_call_ms = (time.perf_counter() - t0) * 1000 / n
    # The 5 ms fast-skip budget in the spec is generous; we are ~100x under it.
    assert per_call_ms < 0.5, per_call_ms
