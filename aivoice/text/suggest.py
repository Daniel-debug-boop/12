"""Mine saved transcripts for glossary terms the fuzzy repair almost matched.

The glossary only corrects a misheard term once it scores at or above
`fuzzy_threshold`. Everything just below that line stays in the transcript as a
near miss ("kubernetties", "post gress", "aisha khaan"). Those strings are the
best source of new `variants`, but only if someone notices them in a log.

`suggest` scans the transcripts this install already saved —
`runtime.save_wav_dir/utt_*.txt`, the log lines the pipeline prints, and any
paths passed with `--from` — and reports two things:

1. **near-miss variants**: token windows that scored below the auto-correct
   threshold but close to a known term;
2. **new terms**: capitalised names repeated away from the start of a sentence
   that the glossary does not know at all ("Nexora Labs", "RTX 4070").

Both are reports, not edits: the user decides what becomes a glossary entry.

Mining is meant to run over months of logs, so the expensive comparison has a
cheap prefilter in front of it: each canonical term is indexed by character
trigrams and a window is only compared against terms that share enough of them.
The scan summary reports files, bytes, transcripts, windows and time so a slow
run is attributable.
"""

from __future__ import annotations

import difflib
import json
import logging
import re
import time
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

from .glossary import Glossary, Term, _norm

log = logging.getLogger(__name__)

_TEXT_SUFFIXES = {".log", ".txt", ".jsonl", ".ndjson", ".json"}
_TOKEN_RE = re.compile(r"[^\W_]+(?:['’._-][^\W_]+)*", re.UNICODE)
_TRANSCRIPT_LINE = re.compile(r"(?:^|\s)\[(\d+)\]\s+[A-Za-z][\w-]*:\s*(.+)$")
# ``corrected:`` / ``glossary fixes:`` lines are post-repair, so mining them
# would suggest variants that already work.
_SKIP_LINE = re.compile(r"glossary fixes:|^\s*corrected:", re.IGNORECASE)
# Saved transcripts store the raw utterance under ``in``; ``out`` is the
# post-rewrite text and must not be mined as if it were STT output.
_TEXT_KEYS = {"in", "raw", "text", "transcript", "transcripts", "utterance", "stt", "input"}
_SKIP_KEYS = {"out", "corrected", "masked", "output", "translation", "rewritten"}

# Sentence-initial capitalisation says nothing about a word being a name.
_STOPWORDS = frozenset(
    {
        "a", "about", "after", "again", "against", "all", "also", "am",
        "an", "and", "any", "are", "as", "at", "be", "because", "been",
        "before", "being", "but", "by", "can", "could", "did", "do",
        "does", "doing", "down", "during", "each", "even", "ever", "few",
        "for", "from", "further", "get", "got", "had", "has", "have",
        "having", "he", "her", "here", "hers", "him", "his", "how", "i",
        "if", "in", "into", "is", "it", "its", "just", "let", "lets",
        "like", "me", "might", "more", "most", "much", "must", "my", "no",
        "nor", "not", "now", "of", "off", "on", "once", "only", "or",
        "other", "our", "ours", "out", "over", "own", "please", "quite",
        "rather", "really", "right", "said", "same", "say", "she", "should",
        "since", "so", "some", "such", "than", "thank", "thanks", "that",
        "the", "their", "theirs", "them", "then", "there", "these", "they",
        "this", "those", "through", "to", "too", "under", "until", "up",
        "upon", "us", "very", "was", "we", "well", "were", "what", "when",
        "where", "which", "while", "who", "whom", "why", "will", "with",
        "would", "yeah", "yes", "yet", "you", "your", "yours",
    }
)


# Weekdays and months are capitalised and repeat in ordinary speech, but they
# are never a product, person or project name worth adding to a glossary.
_CALENDAR_WORDS = frozenset(
    {
        "monday", "tuesday", "wednesday", "thursday", "friday", "saturday",
        "sunday", "january", "february", "march", "april", "may", "june",
        "july", "august", "september", "october", "november", "december",
    }
)


@dataclass(frozen=True)
class MinedText:
    source: str
    text: str


@dataclass(frozen=True)
class ScanReport:
    """What `gather_texts` looked at, so the CLI can print a real summary."""

    texts: tuple[MinedText, ...]
    notes: tuple[str, ...]
    files_scanned: int
    files_skipped: int
    bytes_read: int


@dataclass(frozen=True)
class MiningStats:
    windows: int
    comparisons: int
    elapsed_ms: float
    prefiltered: int = 0


@dataclass(frozen=True)
class Candidate:
    """One suggestion: a spelling variant or a term the glossary lacks."""

    canonical: str
    observed: str
    score: float | None
    count: int
    sources: tuple[str, ...] = ()
    kind: str = "variant"  # "variant" | "new_term"

    def as_dict(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "canonical": self.canonical,
            "variants": [self.observed] if self.kind == "variant" else [],
            "observed": self.observed,
            "score": None if self.score is None else round(self.score, 3),
            "count": self.count,
            "sources": list(self.sources),
        }


@dataclass
class _Aggregate:
    canonical: str
    count: int = 0
    strong: int = 0
    score: float = 0.0
    spellings: Counter[str] = field(default_factory=Counter)
    sources: set[str] = field(default_factory=set)


# --------------------------------------------------------------------------- #
# Sources
# --------------------------------------------------------------------------- #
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
            found.append(match.group(2))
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
    max_files: int = 5000,
    max_bytes: int = 8_000_000,
    max_total_bytes: int = 256_000_000,
) -> ScanReport:
    """Read transcript text from files or directories.

    Files are read once, deduplicated, and binary ones are skipped without being
    decoded. `files_skipped` counts those, plus unreadable files and the ones cut
    off by `max_files`, so a truncated scan is visible in the summary.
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
    files_scanned = 0
    files_skipped = 0
    bytes_read = 0
    for file in files:
        resolved = file.resolve()
        if resolved in seen_files:
            continue
        if len(seen_files) >= max_files:
            notes.append(f"stopped after {max_files} files")
            files_skipped += len(files) - len(seen_files)
            break
        if bytes_read >= max_total_bytes:
            limit = (
                f"{max_total_bytes / 1_000_000:.0f} MB"
                if max_total_bytes >= 1_000_000
                else f"{max_total_bytes} B"
            )
            notes.append(f"stopped after {limit} of logs")
            files_skipped += len(files) - len(seen_files)
            break
        seen_files.add(resolved)
        try:
            blob = file.read_bytes()[:max_bytes]
        except OSError as exc:
            notes.append(f"cannot read {file}: {exc}")
            files_skipped += 1
            continue
        if b"\x00" in blob[:2048]:
            files_skipped += 1
            continue
        files_scanned += 1
        bytes_read += len(blob)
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
    return ScanReport(
        texts=tuple(texts),
        notes=tuple(notes),
        files_scanned=files_scanned,
        files_skipped=files_skipped,
        bytes_read=bytes_read,
    )


# --------------------------------------------------------------------------- #
# Near-miss variants (trigram prefilter + fuzzy scoring)
# --------------------------------------------------------------------------- #
def _trigrams(value: str) -> frozenset[str]:
    padded = f"^{value}$"
    return frozenset(padded[i : i + 3] for i in range(len(padded) - 2))


def _common_tokens(texts: Iterable[MinedText]) -> set[str]:
    """Words so frequent in the corpus that a window made only of them is noise.

    A near-miss is rare by definition; "the team the" is not. Counting tokens
    once is far cheaper than scoring every common-word window.
    """
    counts: Counter[str] = Counter()
    total = 0
    for mined in texts:
        for match in _TOKEN_RE.finditer(mined.text):
            counts[_norm(match.group(0))] += 1
            total += 1
    if not total:
        return set()
    threshold = max(8, int(total * 0.02))
    return {token for token, count in counts.items() if token and count >= threshold}


def _overlaps(span: tuple[int, int], spans: Iterable[tuple[int, int]]) -> bool:
    start, end = span
    return any(not (end <= s or start >= e) for s, e in spans)


def _variant_candidates(
    texts: Iterable[MinedText],
    glossary: Glossary,
    *,
    min_score: float,
    stats: dict[str, float],
) -> list[_Aggregate]:
    forms: list[tuple[Term, str, frozenset[str]]] = []
    postings: dict[str, list[int]] = defaultdict(list)
    for term in glossary.terms:
        form = _norm(term.canonical)
        if len(form) < 4:
            continue
        grams = _trigrams(form)
        index = len(forms)
        forms.append((term, form, grams))
        for gram in grams:
            postings[gram].append(index)
    if not forms:
        return []
    required = [2 if len(form) < 10 else 3 for _term, form, _grams in forms]
    known = {_norm(f) for term in glossary.terms for f in term.all_forms()}
    threshold = glossary.fuzzy_threshold
    aggregates: dict[tuple[str, str], _Aggregate] = {}
    cache: dict[tuple[str, str], float] = {}
    gram_cache: dict[str, frozenset[str]] = {}
    max_window = glossary.max_window
    corpus: list[MinedText] = list(texts)
    # Corpus-filler plus English function words: "team we" is noise even when
    # "we" happens to be rare in this particular corpus.
    common = _common_tokens(corpus) | _STOPWORDS

    for mined in corpus:
        tokens = list(_TOKEN_RE.finditer(mined.text))[:4000]
        if not tokens:
            continue
        norms = [_norm(match.group(0)) for match in tokens]
        # Prefix count of uncommon tokens: O(1) "does this window contain a
        # word that is not corpus filler?" without allocating the window.
        rare_prefix = [0]
        for norm in norms:
            rare_prefix.append(rare_prefix[-1] + (0 if norm in common else 1))
        blocked = [*glossary._protected_spans(mined.text), *glossary.term_spans(mined.text)]
        hits: list[tuple[int, int, str, float, str]] = []
        # Spans the repair pass already corrects. They must also block wider
        # windows: "kubernetties fork" is not a near miss once the tight
        # "kubernetties" is known to be auto-corrected.
        auto_spans: list[tuple[int, int]] = []
        for i in range(len(tokens)):
            for width in range(1, min(max_window, len(tokens) - i) + 1):
                if rare_prefix[i + width] == rare_prefix[i]:
                    stats["prefiltered"] += 1
                    continue
                start, end = tokens[i].start(), tokens[i + width - 1].end()
                if _overlaps((start, end), blocked):
                    continue
                raw = mined.text[start:end].strip()
                window = " ".join(norms[i : i + width])
                if len(window) < 4 or window.isdigit() or window in known:
                    continue
                stats["windows"] += 1
                # Cheap trigram prefilter: only score terms that share enough
                # character trigrams with the window.
                window_grams = gram_cache.get(window)
                if window_grams is None:
                    window_grams = gram_cache[window] = _trigrams(window)
                    if len(gram_cache) > 100_000:
                        gram_cache.clear()
                shared: Counter[int] = Counter()
                for gram in window_grams:
                    for index in postings.get(gram, ()):
                        shared[index] += 1
                best_term, best_score = None, 0.0
                for index, count in shared.items():
                    if count < required[index]:
                        continue
                    term, form, _grams = forms[index]
                    if abs(len(window) - len(form)) / max(len(window), len(form)) > 1 - min_score:
                        continue
                    key = (window, form)
                    score = cache.get(key)
                    if score is None:
                        score = difflib.SequenceMatcher(None, window, form).ratio()
                        cache[key] = score
                    stats["comparisons"] += 1
                    if score > best_score:
                        best_term, best_score = term, score
                if best_term is None or best_score < min_score:
                    continue
                if best_score >= threshold:
                    auto_spans.append((start, end))
                    continue
                hits.append((start, end, best_term.canonical, best_score, raw))

        if auto_spans:
            hits = [
                hit for hit in hits if not _overlaps((hit[0], hit[1]), auto_spans)
            ]

        # "to kuberneddies" and "kuberneddies and" overlap the real miss; keep
        # the tightest, best-scoring window in each region.
        hits.sort(key=lambda hit: hit[3], reverse=True)
        kept: list[tuple[int, int]] = []
        for start, end, canonical, score, raw in hits:
            if _overlaps((start, end), kept):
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
    return list(aggregates.values())


# --------------------------------------------------------------------------- #
# New proper nouns
# --------------------------------------------------------------------------- #
def _sentence_initial(text: str, start: int) -> bool:
    before = text[:start].rstrip()
    return not before or before[-1] in ".!?;:—–"


def _has_internal_cap(word: str) -> bool:
    return any(ch.isupper() for ch in word[1:])


def _new_term_candidates(
    texts: Iterable[MinedText],
    glossary: Glossary,
    *,
    stats: dict[str, float],
) -> list[_Aggregate]:
    known = {_norm(f) for term in glossary.terms for f in term.all_forms()}
    aggregates: dict[str, _Aggregate] = {}
    for mined in texts:
        tokens = list(_TOKEN_RE.finditer(mined.text))
        if not tokens:
            continue
        blocked = [*glossary._protected_spans(mined.text), *glossary.term_spans(mined.text)]
        i = 0
        while i < len(tokens):
            token = tokens[i].group(0)
            if not token[:1].isupper() or token.casefold() in {"i", "i'm", "i've", "i'll", "i'd"}:
                i += 1
                continue
            run = [tokens[i]]
            j = i + 1
            while (
                j < len(tokens)
                and len(run) < 3
                and tokens[j].group(0)[:1].isupper()
                and mined.text[run[-1].end() : tokens[j].start()].strip() == ""
            ):
                run.append(tokens[j])
                j += 1
            start, end = run[0].start(), run[-1].end()
            if _overlaps((start, end), blocked):
                i = j
                continue
            words = [m.group(0) for m in run]
            if all(word.casefold() in _STOPWORDS for word in words):
                i = j
                continue
            key = _norm(" ".join(words))
            if len(key) < 3 or key in known or key in _CALENDAR_WORDS:
                i = j
                continue
            strong = (not _sentence_initial(mined.text, start)) or any(
                _has_internal_cap(word) or any(ch.isdigit() for ch in word) for word in words
            )
            if not strong:
                i = j
                continue
            stats["comparisons"] += 1
            agg = aggregates.get(key)
            if agg is None:
                agg = aggregates[key] = _Aggregate(" ".join(words))
            agg.count += 1
            agg.strong += 1
            agg.spellings[" ".join(words)] += 1
            agg.sources.add(mined.source)
            i = j
    return list(aggregates.values())


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def find_candidates(
    texts: Iterable[MinedText],
    glossary: Glossary,
    *,
    min_score: float = 0.62,
    min_count: int = 2,
    limit: int = 20,
    include_new_terms: bool = True,
) -> tuple[list[Candidate], list[Candidate], MiningStats]:
    """Return (variants, new terms, stats)."""
    started = time.perf_counter()
    corpus = list(texts)
    stats: dict[str, float] = {"windows": 0, "comparisons": 0, "prefiltered": 0}
    variants: list[Candidate] = []
    terms: list[Candidate] = []
    if glossary.terms:
        for agg in _variant_candidates(
            corpus, glossary, min_score=min_score, stats=stats
        ):
            if agg.count < min_count:
                continue
            variants.append(
                Candidate(
                    canonical=agg.canonical,
                    observed=agg.spellings.most_common(1)[0][0],
                    score=agg.score,
                    count=agg.count,
                    sources=tuple(sorted(agg.sources)),
                    kind="variant",
                )
            )
        variants.sort(key=lambda c: (-c.count, -(c.score or 0), c.canonical, c.observed))
        variants = variants[:limit]
    if include_new_terms:
        for agg in _new_term_candidates(corpus, glossary, stats=stats):
            if agg.count < min_count or agg.strong < 1:
                continue
            terms.append(
                Candidate(
                    canonical=agg.spellings.most_common(1)[0][0],
                    observed=agg.spellings.most_common(1)[0][0],
                    score=None,
                    count=agg.count,
                    sources=tuple(sorted(agg.sources)),
                    kind="new_term",
                )
            )
        terms.sort(key=lambda c: (-c.count, c.canonical))
        terms = terms[:limit]
    stats["elapsed_ms"] = (time.perf_counter() - started) * 1000
    return (
        variants,
        terms,
        MiningStats(
            windows=int(stats["windows"]),
            comparisons=int(stats["comparisons"]),
            elapsed_ms=float(stats["elapsed_ms"]),
            prefiltered=int(stats["prefiltered"]),
        ),
    )


def suggest_candidates(
    texts: Iterable[MinedText],
    glossary: Glossary,
    *,
    min_score: float = 0.62,
    min_count: int = 2,
    limit: int = 20,
) -> list[Candidate]:
    """Backwards-compatible variant-only helper."""
    variants, _terms, _stats = find_candidates(
        texts,
        glossary,
        min_score=min_score,
        min_count=min_count,
        limit=limit,
        include_new_terms=False,
    )
    return variants


__all__ = [
    "Candidate",
    "MinedText",
    "MiningStats",
    "ScanReport",
    "find_candidates",
    "gather_texts",
    "suggest_candidates",
]
