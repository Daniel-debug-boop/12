"""Word error rate: the metric the real-model gate fails on."""

from __future__ import annotations

from aivoice.evaluation import tokens, word_error_rate, word_match_rate


def test_tokens_drop_punctuation_and_case():
    assert tokens("Hello, world! It's 4:30 p.m.") == ["hello", "world", "it's", "4", "30", "p", "m"]


def test_identical_text_is_zero():
    assert word_error_rate("the quarterly review is on tuesday", "the quarterly review is on tuesday") == 0


def test_substitution_insertion_deletion():
    assert word_error_rate("a b c d", "a x c d") == 0.25      # one substitution
    assert word_error_rate("a b c d", "a b c d e") == 0.25    # one insertion
    assert word_error_rate("a b c d", "a b d") == 0.25        # one deletion
    assert word_error_rate("a b c d", "w x y z") == 1.0


def test_case_and_punctuation_are_free():
    assert word_error_rate("Send it at four thirty.", "send it at four thirty") == 0.0


def test_empty_inputs():
    assert word_error_rate("", "") == 0.0
    assert word_error_rate("", "something") == 1.0
    assert word_error_rate("something", "") == 1.0


def test_match_rate_is_clamped():
    assert word_match_rate("a", "a") == 1.0
    assert word_match_rate("a b", "x y z") == 0.0   # WER 1.5 clamps to 0
