"""Fast-skip guard: decide in microseconds whether the LLM is worth calling.

For a 1B model on CPU, generation is 10-40x more expensive than everything
else combined. Short acknowledgements ("Yes", "Okay", "Hold on") and already
well-formed sentences gain nothing from a rewrite, so we bypass the model and
send the text straight to TTS.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from enum import Enum

_WORD_RE = re.compile(r"[A-Za-z\u0600-\u06FF\u0900-\u097F]+(?:['’-][A-Za-z]+)*")
_ALPHA_RE = re.compile(r"[A-Za-z\u0600-\u06FF\u0900-\u097F]")

_FILLERS = {
    "um", "umm", "uh", "uhh", "erm", "er", "hmm", "hm", "mm", "mhm", "ah",
    "eh", "oh", "ooh", "like", "so", "well", "right", "okay", "ok",
}
_FILLER_PHRASES = re.compile(
    r"^(?:\s*(?:um+|uh+|erm?|hmm+|mhm|ah|eh|oh|mm|like|you know|i mean|sort of|kind of|"
    r"basically|actually|right|so|well|okay|ok)\s*[,.]?\s*)+$",
    re.IGNORECASE,
)
_SHORT_OK = re.compile(
    r"^(?:yes|yeah|yep|no|nope|ok|okay|sure|right|correct|got it|gotcha|"
    r"hold on|one sec|one moment|just a sec|just a second|wait|thanks|thank you|"
    r"thank you so much|hello|hi|hey|bye|goodbye|see you|sounds good|"
    r"perfect|great|nice|fine|agreed|exactly|absolutely|of course|no problem|"
    r"noted|understood|i see|makes sense|let me check|let me think|"
    r"haan|nahi|theek hai|ji|acha|ok ji)[.!?,]*$",
    re.IGNORECASE,
)
_TERMINAL = re.compile(r"[.!?…]['\"”’)]?$")

_DOUBLED_WORD = re.compile(r"\b([A-Za-z']+)\s+\1\b", re.IGNORECASE)
_LOWER_I = re.compile(r"(?<![\w'])i(?![\w'])")
_AGREEMENT = [
    re.compile(r"\bi\s+(?:is|are|were|has|have)\b", re.IGNORECASE),
    re.compile(r"\b(?:he|she|it)\s+(?:are|am|were|have)\b", re.IGNORECASE),
    re.compile(r"\b(?:they|we|you)\s+(?:is|am|was|has)\b", re.IGNORECASE),
    re.compile(r"\b(?:a|an)\s+(?:a|an)\b", re.IGNORECASE),
    re.compile(
        r"\b(?:my|your|his|her|the|this|that)\s+"
        r"(?:brother|sister|mother|father|friend|teacher|student|boss|manager|"
        r"doctor|child|dog|cat|company|team|person)\s+(?:go|do|have|are|were)\b",
        re.IGNORECASE,
    ),
]
_DANGLING = re.compile(r"\b(?:and|but|or|because|so|that|which|to|of|for|with|the|a|an)\s*[.!?]?$", re.IGNORECASE)
_BAD_PUNCT = re.compile(r"[,.!?]{2,}")


class Action(str, Enum):
    DROP = "drop"          # nothing worth saying (pure filler)
    SKIP_LLM = "skip_llm"  # send (corrected) transcript straight to TTS
    REWRITE = "rewrite"    # call the LLM


@dataclass(frozen=True)
class Decision:
    action: Action
    text: str
    reason: str
    elapsed_ms: float = 0.0


def word_count(text: str) -> int:
    return len(_WORD_RE.findall(text))


def normalize(text: str) -> str:
    text = re.sub(r"\s+", " ", text or "").strip()
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    return text


# Only unambiguous fillers are stripped for the rewrite-fidelity check: "so",
# "like", "right" and "okay" carry meaning in real sentences and stay.
_COVERAGE_FILLERS = frozenset(
    {"um", "umm", "uh", "uhh", "erm", "er", "hmm", "hm", "mm", "mhm", "ah",
     "eh", "oh", "ooh", "basically", "actually"}
)
_COVERAGE_PHRASES = ("you know", "i mean", "sort of", "kind of", "you see", "or something")
_COVERAGE_FILLER_RE = re.compile(
    r"\b(?:" + "|".join(sorted(_COVERAGE_FILLERS)) + r")\b\s*,?", re.IGNORECASE
)
_COVERAGE_PHRASE_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(p) for p in _COVERAGE_PHRASES) + r")\b\s*,?",
    re.IGNORECASE,
)


def strip_fillers(text: str) -> str:
    """Remove spoken filler, which a rewrite is *expected* to delete.

    Fidelity checks use this so that "so um we was going" -> "We were going"
    counts as a faithful rewrite instead of a rewrite that dropped content.
    """
    t = _COVERAGE_PHRASE_RE.sub(" ", normalize(text))
    t = _COVERAGE_FILLER_RE.sub(" ", t)
    return re.sub(r"\s+", " ", t).strip()


def is_filler(text: str) -> bool:
    t = normalize(text).strip(" .,!?;:")
    if not t:
        return True
    if not _ALPHA_RE.search(t):
        return True
    return bool(_FILLER_PHRASES.match(t))


def looks_grammatical(text: str) -> bool:
    """Conservative check: only return True when we are confident.

    A false positive means we skip a useful correction, so every rule here is
    a clear error signal, not a style preference.
    """
    t = normalize(text)
    if not t or not _ALPHA_RE.search(t):
        return False
    if not _TERMINAL.search(t):
        return False
    if not t[0].isupper() and t[0].isalpha():
        return False
    if _DOUBLED_WORD.search(t):
        return False
    if _LOWER_I.search(t):
        return False
    for pat in _AGREEMENT:
        if pat.search(t):
            return False
    if _DANGLING.search(t):
        return False
    if _BAD_PUNCT.search(t):
        return False
    # "i think i think" style repetition of a 3-gram
    words = _WORD_RE.findall(t.lower())
    if len(words) >= 6:
        grams = [" ".join(words[i : i + 3]) for i in range(len(words) - 2)]
        if len(grams) != len(set(grams)):
            return False
    return True


def decide(text: str, *, min_words_for_llm: int = 3, drop_fillers: bool = True,
           skip_if_grammatical: bool = True, force_rewrite: bool = False) -> Decision:
    t0 = time.perf_counter_ns()
    t = normalize(text)
    if not t:
        return Decision(Action.DROP, "", "empty", (time.perf_counter_ns() - t0) / 1e6)
    # Conversational replies must win over the filler list: "okay" is a valid
    # answer, not noise. Pure filler chains still fall through to DROP.
    if _SHORT_OK.match(t):
        return Decision(Action.SKIP_LLM, t, "conversational", (time.perf_counter_ns() - t0) / 1e6)
    if drop_fillers and is_filler(t):
        return Decision(Action.DROP, "", "filler-only", (time.perf_counter_ns() - t0) / 1e6)
    wc = word_count(t)
    if wc == 0:
        return Decision(Action.DROP, "", "no-words", (time.perf_counter_ns() - t0) / 1e6)
    if force_rewrite:
        # Translation is the requested transformation, so a grammatical or
        # short sentence still has to be translated: the fast-skip must not
        # return it unchanged (it did, so translate mode spoke English).
        return Decision(Action.REWRITE, t, "translate-mode", (time.perf_counter_ns() - t0) / 1e6)
    if wc < min_words_for_llm:
        return Decision(Action.SKIP_LLM, t, f"short({wc}w)", (time.perf_counter_ns() - t0) / 1e6)
    if skip_if_grammatical and looks_grammatical(t):
        return Decision(Action.SKIP_LLM, t, "already-grammatical", (time.perf_counter_ns() - t0) / 1e6)
    return Decision(Action.REWRITE, t, "needs-rewrite", (time.perf_counter_ns() - t0) / 1e6)


__all__ = ["Action", "Decision", "decide", "is_filler", "looks_grammatical", "normalize", "word_count"]
