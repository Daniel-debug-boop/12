"""Mine saved transcripts for glossary terms the fuzzy repair almost matched.

The glossary only corrects a misheard term once it scores at or above
`fuzzy_threshold`. Everything just below that line stays in the transcript as a
near miss ("kubernetties", "post gress", "aisha khaan"). Those strings are the
best source of new `variants`, but only if someone notices them in a log.

`aivoice glossary suggest` scans the transcripts this install already saved —
`runtime.save_wav_dir/utt_*.txt`, the log lines the pipeline prints, and any
paths passed with `--from` — scores every token window against the glossary the
same way `correct_transcript` does, and reports the windows that scored below
the auto-correct threshold but above `--min-score`. The output is a list, not an
edit: the user decides which spellings become variants.
"""

from __future__ import annotations

import difflib
import json
import logging
import re
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

from .glossary import Glossary, _norm

log = logging.getLogger(__name__)

_TEXT_SUFFIXES = {".log", ".txt", ".jsonl", ".ndjson", ".json"}
_TOKEN_RE = re.compile(r"[^\W_]+(?:['’._-][^\W_]+)*", re.UNICODE)
_TRANSCRIPT_LINE = re.compile(r"(?:^|\s)\[(\d+)\]\s+([A-Za-z][\w-]*):\s*(.+)$")
# ``corrected:`` / ``glossary fixes:`` lines are post-repair, so mining them
# would suggest variants that already work.
_SKIP_LINE = re.compile(r"glossary fixes:|^\s*corrected:", re.IGNORECASE)
# Saved transcripts store the raw utterance under ``in``; ``out`` is the
# post-rewrite text and must not be mined as if it were STT output.
_TEXT_KEYS = {"in", "raw", "text", "transcript", "transcripts", "utterance", "stt", "input"}
_SKIP_KEYS = {"out", "corrected", "masked", "output", "translation", "rewritten"}


@dataclass(frozen=True)
class MinedText:
    source: str
    text: str


@dataclass(frozen=True)
class Candidate:
    """One near-miss spelling and the canonical term it resembles."""

    canonical: str
    observed: str
    score: float
    count: int
    sources: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, object]:
        return {
            "canonical": self.canonical,
            "variants": [self.observed],
            "score": round(self.score, 3),
            "count": self.count,
            "sources": list(self.sources),
        }


@dataclass
class _Aggregate:
    canonical: str
    count: int = 0
    score: float = 0.0
    spellings: Counter[str] = field(default_factory=Counter)
    sources: set[str] = field(default_factory=set)


def _json_strings(value: object, *, depth: int = 0) -> Iterator[str]:
    if depth > 8:
        return
    if isinstance(value, dict):
        for key, item in value.items():
            name = str(key).lower()
            if name in _SKIP_KEYS:
                continue
            if isinstance(item, str):
                if name in _TEXT_KEYS and item.strip():
                    yield item
            elif isinstance(item, (dict, list)):
                yield from _json_strings(item, depth=depth + 1)
    elif isinstance(value, list):
        for item in value:
            yield from _json_strings(item, depth=depth + 1)


def _lines(text: str) -> list[str]:
    found: list[str] = []
    for line in text.splitlines():
        if _SKIP_LINE.search(line):
            continue
        match = _TRANSCRIPT_LINE.search(line)
        if match:
            found.append(match.group(3))
    return found


def _extract(suffix: str, text: str) -> list[str]:
    # Saved utterances are ``utt_*.txt`` files that contain JSON.
    stripped = text.lstrip()
    if suffix == ".json" or (suffix == ".txt" and stripped[:1] in {"{", "["}):
        try:
            return list(_json_strings(json.loads(text)))
        except json.JSONDecodeError:
            return []
    if suffix in {".jsonl", ".ndjson"}:
        out: list[str] = []
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                out.extend(_json_strings(json.loads(line)))
            except json.JSONDecodeError:
                continue
        return out
    return _lines(text)


def gather_texts(
    paths: Iterable[str | Path],
    *,
    max_files: int = 500,
    max_bytes: int = 8_000_000,
) -> tuple[list[MinedText], list[str]]:
    """Read transcript text from files or directories.

    Returns the deduplicated texts and a list of notes (missing paths, limits),
    so the CLI can say what it actually looked at.
    """
    files: list[Path] = []
    notes: list[str] = []
    for raw_path in paths:
        path = Path(raw_path).expanduser()
        if path.is_dir():
            files.extend(
                sorted(
                    f
                    for f in path.rglob("*")
                    if f.is_file() and f.suffix.lower() in _TEXT_SUFFIXES
                )
            )
        elif path.is_file():
            files.append(path)
        else:
            notes.append(f"not found: {path}")

    texts: list[MinedText] = []
    seen_files: set[Path] = set()
    seen_text: set[str] = set()
    for file in files:
        resolved = file.resolve()
        if resolved in seen_files:
            continue
        if len(seen_files) >= max_files:
            notes.append(f"stopped after {max_files} files")
            break
        seen_files.add(resolved)
        try:
            blob = file.read_bytes()[:max_bytes]
        except OSError as exc:
            notes.append(f"cannot read {file}: {exc}")
            continue
        if b"\x00" in blob[:2048]:
            continue
        try:
            payload = _extract(file.suffix.lower(), blob.decode("utf-8", "ignore"))
        except OSError as exc:  # pragma: no cover - read already succeeded
            notes.append(f"cannot read {file}: {exc}")
            continue
        for piece in payload:
            text = " ".join(piece.split())
            key = text.casefold()
            if not text or key in seen_text:
                continue
            seen_text.add(key)
            texts.append(MinedText(str(file), text))
    return texts, notes


def suggest_candidates(
    texts: Iterable[MinedText],
    glossary: Glossary,
    *,
    min_score: float = 0.62,
    min_count: int = 2,
    limit: int = 20,
    max_tokens_per_text: int = 4000,
) -> list[Candidate]:
    """Windows below the auto-correct threshold but close to a known term."""
    if not glossary.terms:
        return []
    forms = [(term, _norm(term.canonical)) for term in glossary.terms]
    forms = [(term, form) for term, form in forms if len(form) >= 4]
    if not forms:
        return []
    known = {_norm(f) for term in glossary.terms for f in term.all_forms()}
    threshold = glossary.fuzzy_threshold
    if min_score >= threshold:
        return []

    aggregates: dict[tuple[str, str], _Aggregate] = {}
    cache: dict[tuple[str, str], float] = {}
    for mined in texts:
        tokens = list(_TOKEN_RE.finditer(mined.text))[:max_tokens_per_text]
        if not tokens:
            continue
        hits: list[tuple[int, int, str, float, str]] = []
        # A window that contains a term plus a neighbour ("Kubernetes and")
        # scores deceptively close to the term; skip anything overlapping a
        # match the glossary already makes.
        blocked = [*glossary._protected_spans(mined.text), *glossary.term_spans(mined.text)]
        for i in range(len(tokens)):
            for width in range(1, min(glossary.max_window, len(tokens) - i) + 1):
                start, end = tokens[i].start(), tokens[i + width - 1].end()
                if any(not (end <= s or start >= e) for s, e in blocked):
                    continue
                raw = mined.text[start:end].strip()
                window = _norm(raw)
                if len(window) < 4 or window.isdigit() or window in known:
                    continue
                best_term, best_score = None, 0.0
                for term, form in forms:
                    if abs(len(window) - len(form)) / max(len(window), len(form)) > 1 - min_score:
                        continue
                    key = (window, form)
                    score = cache.get(key)
                    if score is None:
                        score = difflib.SequenceMatcher(None, window, form).ratio()
                        cache[key] = score
                    if score > best_score:
                        best_term, best_score = term, score
                if best_term is None or best_score < min_score or best_score >= threshold:
                    continue
                hits.append((start, end, best_term.canonical, best_score, raw))

        # "to kuberneddies" and "kuberneddies and" overlap the real miss; keep
        # the tightest, best-scoring window in each region.
        hits.sort(key=lambda hit: hit[3], reverse=True)
        kept: list[tuple[int, int]] = []
        for start, end, canonical, score, raw in hits:
            if any(not (end <= s or start >= e) for s, e in kept):
                continue
            kept.append((start, end))
            window = _norm(raw)
            agg = aggregates.get((canonical, window))
            if agg is None:
                agg = aggregates[(canonical, window)] = _Aggregate(canonical)
            agg.count += 1
            agg.score = max(agg.score, score)
            agg.spellings[raw] += 1
            agg.sources.add(mined.source)

    candidates = [
        Candidate(
            canonical=agg.canonical,
            observed=agg.spellings.most_common(1)[0][0],
            score=agg.score,
            count=agg.count,
            sources=tuple(sorted(agg.sources)),
        )
        for agg in aggregates.values()
        if agg.count >= min_count
    ]
    candidates.sort(key=lambda c: (-c.count, -c.score, c.canonical, c.observed))
    return candidates[:limit]


__all__ = ["Candidate", "MinedText", "gather_texts", "suggest_candidates"]
