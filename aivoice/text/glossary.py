"""Business glossary: pin names/prices/tech terms across STT and the LLM.

Three defences, in order of strength:

1. `stt_prompt`  - bias Whisper's decoder toward canonical spellings.
2. `correct_transcript` - repair near-miss STT output (exact variants + fuzzy).
3. `protect` / `restore` - mask facts as ``[[T0]]`` before the LLM and put the
   canonical text back afterwards. If the LLM drops or mangles a mask, we
   refuse the rewrite and fall back to the (already corrected) transcript, so a
   price or a person's name can never silently disappear.
"""

from __future__ import annotations

import difflib
import json
import logging
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from ..errors import ConfigError

log = logging.getLogger(__name__)

# Small models reproduce ``[[T0]]`` loosely (``[T0]``, ``[[T 0]]``, ``[[t0]``).
# Accepting the variants keeps a name or price from being spoken as a placeholder.
_MASK_RE = re.compile(r"\[\[?\s*([TP])\s*(\d+)\s*\]?\]?", re.IGNORECASE)
_TOKEN_RE = re.compile(r"[^\W_]+(?:['’._-][^\W_]+)*", re.UNICODE)
# Numeric tokens for the translation fidelity check: any digit run, possibly
# with thousands separators and a decimal part. Commas are stripped before
# comparison so "4,500" and "4500" are treated as the same value.
# Numeric tokens for the translation fidelity check: any digit run, possibly
# with thousands separators and a decimal part. Commas are stripped before
# comparison so "4,500" and "4500" are treated as the same value. Unicode
# digit scripts (Arabic-Indic used by Urdu, extended Arabic-Indic,
# Devanagari) are normalised to ASCII first.
_DIGIT_SCRIPTS = (
    "٠١٢٣٤٥٦٧٨٩",  # Arabic-Indic (Urdu/Arabic)
    "۰۱۲۳۴۵۶۷۸۹",  # Extended Arabic-Indic (Persian)
    "०१२३४५६७८९",  # Devanagari (Hindi)
)
_ASCII_DIGITS = "0123456789"
_DIGIT_MAP = {}
for _script in _DIGIT_SCRIPTS:
    for _src, _dst in zip(_script, _ASCII_DIGITS):
        _DIGIT_MAP[_src] = _dst


def _ascii_digits(text: str) -> str:
    return "".join(_DIGIT_MAP.get(ch, ch) for ch in (text or ""))


_NUMBER_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")


def _normalize_number(token: str) -> str:
    token = (token or "").replace(",", "")
    if "." in token:
        intpart, frac = token.split(".", 1)
        if intpart.isdigit() and intpart:
            intpart = str(int(intpart))
        return intpart + "." + frac
    if token.isdigit() and token:
        return str(int(token))
    return token


def _numbers(text: str) -> set[str]:
    """Set of normalised numeric tokens in ``text`` (commas removed)."""
    return {_normalize_number(m) for m in _NUMBER_RE.findall(_ascii_digits(text or ""))}
# Scripts written without spaces (CJK, kana, hangul) have no word boundary to
# anchor a term on, so those terms are matched without lookarounds.
_CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7af]")
_WORD_RE = re.compile(r"\S+")
_FILLER_WORDS = {"um", "umm", "uh", "uhh", "erm", "hmm", "mm", "mhm", "ah", "eh"}


@dataclass(frozen=True)
class Term:
    canonical: str
    variants: tuple[str, ...] = ()
    case_sensitive: bool = False

    def all_forms(self) -> tuple[str, ...]:
        return (self.canonical, *self.variants)


@dataclass(frozen=True)
class Correction:
    original: str
    corrected: str
    start: int
    end: int
    score: float
    exact: bool


@dataclass(frozen=True)
class Masked:
    text: str
    mapping: dict[str, str] = field(default_factory=dict)  # mask -> canonical
    patterns: dict[str, str] = field(default_factory=dict)  # mask -> raw match


def _norm(s: str) -> str:
    # Unicode-aware: ``Müller`` and ``Muller`` stay comparable, and a Devanagari
    # or Cyrillic term is not normalised down to an empty string.
    return re.sub(r"[\W_]+", " ", s.lower()).strip()


def _form_pattern(form: str) -> str:
    """Pattern for one glossary form, without a boundary when its script has none."""
    esc = re.escape(form)
    if _CJK_RE.search(form[:1]) or _CJK_RE.search(form[-1:]):
        return esc
    return rf"(?<![\w]){esc}(?![\w])"


class Glossary:
    def __init__(
        self,
        terms: Iterable[Term] = (),
        protected_patterns: Iterable[str] = (),
        *,
        fuzzy_threshold: float = 0.88,
        max_window: int = 4,
    ) -> None:
        self.terms = tuple(terms)
        self.protected_patterns = tuple(protected_patterns)
        self.fuzzy_threshold = fuzzy_threshold
        self.max_window = max_window
        self._compiled_protected = [re.compile(p, re.IGNORECASE) for p in self.protected_patterns]
        # Longest-first so "New York" wins over "York".
        forms: list[tuple[str, Term]] = []
        for term in self.terms:
            for form in term.all_forms():
                if form.strip():
                    forms.append((form, term))
        forms.sort(key=lambda x: len(x[0]), reverse=True)
        self._forms = forms
        self._mask_re: re.Pattern[str] | None = None
        if forms:
            # Each form carries its own boundaries; a shared prefix/suffix would
            # break the space-less scripts that cannot use a lookaround.
            alts = "|".join(_form_pattern(f) for f, _ in forms)
            self._mask_re = re.compile(rf"(?:{alts})", re.IGNORECASE)
        self._case_sensitive = {t.canonical: t.case_sensitive for t in self.terms}

    # ------------------------------------------------------------------ #
    @classmethod
    def load(cls, path: str | Path | None) -> Glossary:
        if not path:
            return cls()
        p = Path(path)
        if not p.exists():
            log.warning("glossary not found at %s; continuing without it", p)
            return cls()
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ConfigError(f"cannot read glossary {p}: {exc}") from exc
        terms: list[Term] = []
        for item in raw.get("terms", []):
            if isinstance(item, str):
                terms.append(Term(item))
            elif isinstance(item, dict) and item.get("canonical"):
                terms.append(
                    Term(
                        canonical=str(item["canonical"]),
                        variants=tuple(str(v) for v in item.get("variants", ())),
                        case_sensitive=bool(item.get("case_sensitive", False)),
                    )
                )
        return cls(
            terms,
            protected_patterns=tuple(raw.get("protected_patterns", ())),
            fuzzy_threshold=float(raw.get("fuzzy_threshold", 0.88)),
            max_window=int(raw.get("max_window", 4)),
        )

    def __len__(self) -> int:
        return len(self.terms)

    def __bool__(self) -> bool:
        return bool(self.terms or self.protected_patterns)

    @property
    def canonical_terms(self) -> list[str]:
        return [t.canonical for t in self.terms]

    def stt_prompt(self, max_chars: int = 400) -> str | None:
        """Comma list of canonical spellings used as Whisper's initial prompt."""
        if not self.terms:
            return None
        out: list[str] = []
        for term in self.terms:
            if len(", ".join([*out, term.canonical])) > max_chars:
                break
            out.append(term.canonical)
        return ", ".join(out) + "." if out else None

    # ------------------------------------------------------------------ #
    def correct_transcript(self, text: str) -> tuple[str, list[Correction]]:
        """Repair STT spelling of known terms. Exact variants first, then fuzzy."""
        if not text or not self.terms:
            return text, []
        corrections: list[Correction] = []
        # 1) Exact variant -> canonical (case-insensitive, word-bounded).
        for term in self.terms:
            for form in term.all_forms():
                if form == term.canonical:
                    continue
                flags = 0 if term.case_sensitive else re.IGNORECASE
                pat = re.compile(_form_pattern(form), flags)
                for m in pat.finditer(text):
                    if m.group(0) == term.canonical:
                        continue
                    corrections.append(
                        Correction(m.group(0), term.canonical, m.start(), m.end(), 1.0, True)
                    )
        for c in sorted(corrections, key=lambda c: c.start, reverse=True):
            text = text[: c.start] + c.corrected + text[c.end :]

        # 2) Fuzzy over token windows (skip if already exact-corrected heavily).
        tokens = list(_TOKEN_RE.finditer(text))
        if not tokens:
            return text, corrections
        protected_spans = self._protected_spans(text)
        forms = [
            (_norm(t.canonical), t)
            for t in self.terms
            if len(_norm(t.canonical)) >= 4
        ]
        if not forms:
            return text, corrections

        replacements: list[Correction] = []
        used: list[tuple[int, int]] = []
        for i in range(len(tokens)):
            for w in range(1, self.max_window + 1):
                if i + w > len(tokens):
                    break
                start, end = tokens[i].start(), tokens[i + w - 1].end()
                if any(not (end <= s or start >= e) for s, e in used):
                    continue
                if any(not (end <= s or start >= e) for s, e in protected_spans):
                    continue
                window_raw = text[start:end]
                window = _norm(window_raw)
                if len(window) < 4 or window.isdigit():
                    continue
                best_score, best_term = 0.0, None
                for form, term in forms:
                    if window == form:
                        continue
                    score = difflib.SequenceMatcher(None, window, form).ratio()
                    if score > best_score:
                        best_score, best_term = score, term
                if best_term is not None and best_score >= self.fuzzy_threshold:
                    # Don't rewrite a window that is already the canonical spelling.
                    if window_raw.strip() == best_term.canonical:
                        continue
                    used.append((start, end))
                    replacements.append(
                        Correction(window_raw, best_term.canonical, start, end, best_score, False)
                    )
        for c in sorted(replacements, key=lambda c: c.start, reverse=True):
            text = text[: c.start] + c.corrected + text[c.end :]
        return text, corrections + replacements

    # ------------------------------------------------------------------ #
    def protect(self, text: str) -> Masked:
        """Replace known terms and protected patterns with ``[[T0]]`` masks."""
        if not text:
            return Masked(text)
        mapping: dict[str, str] = {}
        patterns: dict[str, str] = {}
        counter = {"T": 0, "P": 0}

        def repl_term(m: re.Match) -> str:
            raw = m.group(0)
            term = self._term_for(raw)
            if term is not None and term.case_sensitive and raw != term.canonical:
                return raw
            key = f"[[T{counter['T']}]]"
            counter["T"] += 1
            mapping[key] = term.canonical if term else raw
            return key

        out = text
        if self._mask_re is not None:
            out = self._mask_re.sub(repl_term, out)
        for pat in self._compiled_protected:
            def repl_pat(m: re.Match, pat=pat) -> str:
                key = f"[[P{counter['P']}]]"
                counter["P"] += 1
                patterns[key] = m.group(0)
                return key

            out = pat.sub(repl_pat, out)
        return Masked(out, mapping, patterns)

    def restore(self, text: str, masked: Masked) -> tuple[str, bool]:
        """Put canonical text back. Returns (text, all_masks_recovered).

        Mask variants are accepted and full-width brackets are normalised. A
        mask the model invented (not in the mapping) is removed instead of
        being spoken aloud as ``[[T3]]``; it cannot stand for a source fact, so
        it does not count as fact loss.
        """
        if not masked.mapping and not masked.patterns:
            return text, True
        normalized = (
            text.replace("［", "[")
            .replace("］", "]")
            .replace("【", "[")
            .replace("】", "]")
        )
        seen: set[str] = set()
        unknown: set[str] = set()

        def repl(m: re.Match) -> str:
            kind, idx = m.group(1).upper(), m.group(2)
            key = f"[[{kind}{idx}]]"
            if key in masked.mapping:
                seen.add(key)
                return masked.mapping[key]
            if key in masked.patterns:
                seen.add(key)
                return masked.patterns[key]
            unknown.add(key)
            return ""

        out = _MASK_RE.sub(repl, normalized)
        if unknown:
            log.warning(
                "LLM invented %d unknown mask(s) %s; removed them",
                len(unknown),
                sorted(unknown),
            )
        expected = set(masked.mapping) | set(masked.patterns)
        missing = expected - seen
        if missing:
            log.warning("LLM dropped %d protected token(s): %s", len(missing), sorted(missing))
        return re.sub(r"[ \t]{2,}", " ", out), not missing

    def apply_llm_output(self, original: str, llm_output: str, masked: Masked, *, strict: bool = True) -> str:
        """Restore masks; if the model lost a fact, fall back to the original."""
        candidate = (llm_output or "").strip()
        if not candidate:
            return original
        restored, lossless = self.restore(candidate, masked)
        restored = restored.strip()
        if not restored:
            return original
        if strict and not lossless:
            log.warning("fact-loss detected in LLM output; using corrected transcript instead")
            return original
        # Number fidelity: a translation (or rewrite) must not invent numeric
        # values that were not in the source. This catches hallucinations such as
        # "the total is 1,200" when the source only mentions 4,500.
        if strict:
            invented = _numbers(restored) - _numbers(original)
            if invented:
                log.warning(
                    "invented number(s) in LLM output %s; using corrected transcript instead",
                    sorted(invented),
                )
                return original
        return restored

    # ------------------------------------------------------------------ #
    def _term_for(self, raw: str) -> Term | None:
        low = raw.lower()
        for form, term in self._forms:
            if form.lower() == low:
                return term
        return None

    def term_spans(self, text: str) -> list[tuple[int, int]]:
        """Spans already covered by a canonical term or a listed variant."""
        if self._mask_re is None:
            return []
        return [(m.start(), m.end()) for m in self._mask_re.finditer(text)]

    def _protected_spans(self, text: str) -> list[tuple[int, int]]:
        spans: list[tuple[int, int]] = []
        for pat in self._compiled_protected:
            spans.extend((m.start(), m.end()) for m in pat.finditer(text))
        return spans


__all__ = ["FILLER_WORDS", "Correction", "Glossary", "Masked", "Term"]
FILLER_WORDS = _FILLER_WORDS
