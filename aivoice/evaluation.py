"""Measuring transcription quality.

The end-to-end suite has to fail on a *number*, not on a vibe, so the word error
rate lives here rather than inside a test: `aivoice selftest` can use the same
implementation and the result is unit-tested without models or audio hardware.

WER is the standard Levenshtein edit distance over word tokens, divided by the
number of reference words: 0.0 is a perfect transcript, 1.0 means every word is
wrong. Punctuation and case are normalised away because the tiny ASR model has
no punctuation head.
"""

from __future__ import annotations

import re

_WORD = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


def tokens(text: str) -> list[str]:
    """Lowercase word tokens, punctuation removed."""
    return _WORD.findall(text.lower().replace("’", "'"))


def _edit_distance(ref: list[str], hyp: list[str]) -> int:
    if not ref:
        return len(hyp)
    previous = list(range(len(hyp) + 1))
    for i, ref_word in enumerate(ref, start=1):
        current = [i] + [0] * len(hyp)
        for j, hyp_word in enumerate(hyp, start=1):
            current[j] = min(
                previous[j] + 1,  # deletion from the hypothesis
                current[j - 1] + 1,  # insertion
                previous[j - 1] + (ref_word != hyp_word),  # substitution
            )
        previous = current
    return previous[-1]


def word_error_rate(reference: str, hypothesis: str) -> float:
    """Word error rate of `hypothesis` against `reference` (0.0 .. unbounded)."""
    ref, hyp = tokens(reference), tokens(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    return _edit_distance(ref, hyp) / len(ref)


def word_match_rate(reference: str, hypothesis: str) -> float:
    """1 - WER, clamped to [0, 1]; handy for human-readable reports."""
    return max(0.0, 1.0 - word_error_rate(reference, hypothesis))


__all__ = ["tokens", "word_error_rate", "word_match_rate"]
