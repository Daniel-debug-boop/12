"""Streaming sentence/clause chunker.

Feeds tokens from the LLM and yields speakable chunks as soon as they are
complete, so TTS starts on clause 1 while the model is still writing clause 2.
This is what turns a 1.5 s generation into ~400 ms perceived latency.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_ABBREVIATIONS = {
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "eg", "ie",
    "no", "fig", "approx", "inc", "ltd", "co", "dept", "est", "min", "max",
    "vol", "rev", "gen", "gov", "sen", "rep", "capt", "lt", "sgt", "col",
    "maj", "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept",
    "oct", "nov", "dec", "mon", "tue", "wed", "thu", "fri", "sat", "sun",
}
_TERMINALS = ".!?…。！？۔।"
_CLAUSES = ",;:—–、，"
_TRAILING_JUNK = " \t\r\n\"'“”‘’"
_MD_BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")
_WS = re.compile(r"[ \t\r\n]+")


def _looks_like_abbrev(buf: str, dot_index: int) -> bool:
    """True if the '.' at `dot_index` belongs to an abbreviation/number."""
    if dot_index == 0:
        return False
    # numeric: 3.14, 1.2.3
    if buf[dot_index - 1].isdigit():
        return True
    # single capital initial: "J. Smith", "U.S."
    token_start = max(buf.rfind(" ", 0, dot_index), buf.rfind("\n", 0, dot_index)) + 1
    token = buf[token_start:dot_index].strip("()[]{}\"'")
    if not token:
        return False
    if len(token) == 1 and token.isalpha():
        return True
    if re.fullmatch(r"(?:[A-Za-z]\.)+[A-Za-z]", token):
        return True
    low = token.lower().replace(".", "")
    if low in _ABBREVIATIONS:
        return True
    # e.g / i.e / U.S.A.
    return "." in token and all(len(p) <= 2 for p in token.split(".") if p)


@dataclass
class ChunkerConfig:
    min_chars: int = 18          # don't emit tiny fragments mid-sentence
    max_chars: int = 110         # soft target; split at clause when exceeded
    hard_max: int = 180          # absolute cap; split at word boundary
    first_min_chars: int = 12    # allow an earlier first chunk for latency


class SentenceChunker:
    def __init__(
        self,
        min_chars: int = 18,
        max_chars: int = 110,
        hard_max: int = 180,
        first_min_chars: int = 12,
    ) -> None:
        if min_chars < 1 or max_chars < min_chars or hard_max < max_chars:
            raise ValueError("require 1 <= min_chars <= max_chars <= hard_max")
        self.min_chars = min_chars
        self.max_chars = max_chars
        self.hard_max = hard_max
        self.first_min_chars = min(first_min_chars, min_chars)
        self._buf = ""
        self._emitted = 0

    def feed(self, token: str) -> list[str]:
        if token:
            self._buf += token
            self._buf = _WS.sub(" ", self._buf)
        out: list[str] = []
        while True:
            cut = self._find_cut()
            if cut is None:
                break
            chunk, self._buf = self._buf[:cut], self._buf[cut:]
            chunk = self._clean(chunk)
            if chunk:
                out.append(chunk)
                self._emitted += 1
            self._buf = self._buf.lstrip(_TRAILING_JUNK)
        return out

    def flush(self) -> list[str]:
        chunk = self._clean(self._buf)
        self._buf = ""
        if not chunk:
            return []
        self._emitted += 1
        return [chunk]

    # ------------------------------------------------------------------ #
    @property
    def pending(self) -> str:
        return self._buf

    def _min_for_next(self) -> int:
        return self.first_min_chars if self._emitted == 0 else self.min_chars

    def _find_cut(self) -> int | None:
        buf = self._buf
        n = len(buf)
        if n == 0:
            return None
        min_chars = self._min_for_next()
        for i, ch in enumerate(buf):
            nxt = buf[i + 1] if i + 1 < n else ""
            at_boundary = nxt == "" or nxt in " \t\r\n\"'”’)]}"
            if ch in _TERMINALS and at_boundary:
                if ch == "." and _looks_like_abbrev(buf, i):
                    continue
                if i + 1 >= min_chars:
                    return i + 1
            elif ch in _CLAUSES and at_boundary:
                if i + 1 >= min_chars and i + 1 >= self.min_chars:
                    return i + 1
            elif ch in "\n" and i + 1 >= min_chars:
                return i + 1
        # Soft cap: prefer the last clause/space before max_chars.
        if n >= self.max_chars:
            window = buf[: self.max_chars]
            for sep in (",", ";", ":", " —", " –"):
                idx = window.rfind(sep)
                if idx >= self._min_for_next():
                    return idx + len(sep)
            idx = window.rfind(" ")
            if idx >= self._min_for_next():
                return idx + 1
        # Hard cap.
        if n >= self.hard_max:
            idx = buf.rfind(" ", 0, self.hard_max)
            return idx + 1 if idx > 0 else self.hard_max
        return None

    @staticmethod
    def _clean(chunk: str) -> str:
        chunk = _MD_BULLET.sub("", chunk.strip())
        chunk = chunk.strip(_TRAILING_JUNK)
        chunk = re.sub(r"\s+([,.;:!?])", r"\1", chunk)
        chunk = re.sub(r"\s{2,}", " ", chunk)
        if not re.search(r"[A-Za-z0-9\u0600-\u06FF\u0900-\u097F]", chunk):
            return ""
        return chunk


def split_text(text: str, **kwargs) -> list[str]:
    """Non-streaming convenience wrapper."""
    ch = SentenceChunker(**kwargs)
    return ch.feed(text) + ch.flush()


__all__ = ["ChunkerConfig", "SentenceChunker", "split_text"]
