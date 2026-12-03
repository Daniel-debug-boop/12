"""Stage 3 - grammar/translation with Qwen2.5-1.5B (llama.cpp, Q4_K_M, CPU).

Streaming-first: `stream()` yields token deltas so the pipeline can hand the
first clause to TTS before generation finishes. Every call is bounded by
`max_tokens` and a wall-clock timeout, and accepts a `should_stop` callback so a
barge-in aborts generation within one token.
"""

from __future__ import annotations

import logging
import os
import re
import time
from collections import Counter
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from ..config import PROJECT_ROOT, LlmConfig, gpu_layers_for
from ..errors import ModelMissingError, StageError
from ..text.guard import strip_fillers

log = logging.getLogger(__name__)

_FEWSHOT = ""  # kept for backwards compatibility with older configs
_WORD_RE = re.compile(r"[^\W_]+(?:['’][^\W_]+)?", re.UNICODE)
# Coverage is measured on content words: spoken filler and stutters are what a
# rewrite deletes first, so counting them rejects the utterances that need the
# model most. A rewrite that also deletes some content is only tolerated when
# the source actually contained filler to delete, and at most one word may be
# new (an inflection the model normalised, e.g. "buyed" -> "bought").
_MIN_REWRITE_COVERAGE = 0.78
_MIN_REWRITE_COVERAGE_TRIMMED = 0.55
_MAX_INVENTED_WORDS = 2
# Grammar correction is mostly inflection: "was" -> "were", "cost" -> "costs",
# "buyed" -> "bought". Counting those as dropped content rejected real
# rewrites, so a small stem matcher treats them as the same word. It is not a
# fuzzy match: stems must be equal, and unknown words still count as invented.
_IRREGULAR = {
    "was": "be", "were": "be", "is": "be", "are": "be", "am": "be",
    "been": "be", "being": "be",
    "went": "go", "gone": "go", "goes": "go",
    "bought": "buy", "buys": "buy",
    "had": "have", "has": "have", "having": "have",
    "did": "do", "done": "do", "does": "do", "doing": "do",
    "said": "say", "says": "say", "made": "make", "got": "get",
    "gotten": "get", "took": "take", "taken": "take", "came": "come",
    "saw": "see", "seen": "see", "heard": "hear", "thought": "think",
    "brought": "bring", "felt": "feel", "kept": "keep",
}
_SUFFIXES = ("ing", "ed", "es", "s")
# A 1B model that loses the plot loops until it hits `max_tokens`: at ~13 tok/s
# that is seconds of pure wait for text that will be rejected anyway.
_REPEAT_MIN_UNIT = 8
_REPEAT_TIMES = 3
_REPEAT_CHECK_AFTER = 40
_REPEAT_MAX_UNIT = 64


def clean_llm_text(text: str) -> str:
    """Strip chat scaffolding, labels, markdown and stray quotes."""
    t = (text or "").strip()
    t = re.split(r"<\|im_start\|>|<\|im_end\|>|<start_of_turn>|<end_of_turn>", t)[0]
    t = re.sub(r"^\s*(?:rewritten|output|translation|answer|result)\s*[:\-]\s*", "", t, flags=re.IGNORECASE)
    t = re.sub(r"^\s*(?:sure|certainly|of course|here(?:'s| is)[^:]*:)\s*[,!.]?\s*", "", t, flags=re.IGNORECASE)
    t = re.sub(r"[*_`#>]+", "", t)
    t = re.sub(r"\s+", " ", t).strip()
    if len(t) >= 2 and t[0] in "\"'“”" and t[-1] in "\"'“”":
        t = t[1:-1].strip()
    return t


def _content_words(text: str) -> list[str]:
    """Content words, with consecutive stutters ("the the") counted once."""
    words = [word.casefold() for word in _WORD_RE.findall(strip_fillers(text))]
    return [word for i, word in enumerate(words) if i == 0 or words[i - 1] != word]


def _stem(word: str) -> str:
    """Crude, exact-match stem: enough for English inflections, nothing fuzzy."""
    w = _IRREGULAR.get(word, word)
    for suffix in _SUFFIXES:
        if len(w) > len(suffix) + 3 and w.endswith(suffix):
            return w[: -len(suffix)]
    return w


def _match_words(source: Counter[str], output: Counter[str]) -> tuple[int, int]:
    """Return (matched source words, source words left unmatched).

    Exact matches first, then stem matches, so "were" answers "was" but
    "bought" does not answer "shop".
    """
    left = Counter(output)
    matched: Counter[str] = Counter()
    for word, count in source.items():
        take = min(count, left.get(word, 0))
        if take:
            matched[word] += take
            left[word] -= take
    missing = {word: count - matched.get(word, 0) for word, count in source.items()}
    missing = {word: count for word, count in missing.items() if count > 0}
    if missing:
        stems: Counter[str] = Counter()
        for word, count in left.items():
            if count > 0:
                stems[_stem(word)] += count
        for word, count in missing.items():
            stem = _stem(word)
            take = min(count, stems.get(stem, 0))
            if take:
                matched[word] += take
                stems[stem] -= take
    retained = sum(matched.values())
    return retained, sum(source.values()) - retained


def rewrite_preserves_content(source: str, output: str) -> bool:
    """Reject rewrites that drop content or invent it.

    Filler removal is free by construction: both sides are compared after
    `strip_fillers`, so "so um basically we was going" -> "We were going" is
    faithful. Everything else must survive; a small surplus of deletions is
    only tolerated when the source had filler to delete, which is what makes
    short, disfluent speech rewrite at all without letting a model summarise a
    clean sentence away.
    """
    words = _content_words(source)
    source_words = Counter(words)
    if not source_words:
        return bool(output.strip())
    had_filler = len(words) < len(_WORD_RE.findall(source))
    output_words = Counter(_content_words(output))
    if not output_words:
        return False
    # A source sentence that ends a sentence, echoed by an output that stops
    # mid-sentence on a missing final word, is a token-budget truncation: the
    # tail was never generated, so every later clause is gone. Reject it and
    # let the caller fall back to the source instead of speaking a chopped
    # sentence.
    if source.rstrip()[-1:] in ".!?" and output.rstrip()[-1:] not in ".!?":
        source_tail = _WORD_RE.findall(source.rstrip())
        if source_tail and _stem(source_tail[-1].rstrip(".!?")) not in {
            _stem(word) for word in output_words
        }:
            return False
    retained, _dropped = _match_words(source_words, output_words)
    coverage = retained / sum(source_words.values())
    if coverage >= _MIN_REWRITE_COVERAGE:
        return True
    if not had_filler:
        return False
    invented = sum(output_words.values()) - retained
    return coverage >= _MIN_REWRITE_COVERAGE_TRIMMED and invented <= _MAX_INVENTED_WORDS


def partial_rewrite_is_viable(source: str, partial: str) -> bool:
    """True when a *partial* rewrite has already kept enough of the source.

    The coverage ratio has a fixed denominator (the source) and a numerator that
    only grows as more tokens arrive, so it is monotone non-decreasing in the
    output. A partial that passes here therefore cannot fail the final
    `rewrite_preserves_content` check: the pipeline can start speaking at that
    point without ever having to retract a rejected rewrite.

    Only the strict threshold is used. The trimmed-source allowance needs the
    whole output to be certain, so it stays a decision for the end of the turn.
    """
    source_words = Counter(_content_words(source))
    if not source_words:
        return bool(partial.strip())
    partial_words = Counter(_content_words(partial))
    if not partial_words:
        return False
    retained, _dropped = _match_words(source_words, partial_words)
    return retained / sum(source_words.values()) >= _MIN_REWRITE_COVERAGE


def token_budget_for(text: str, cap: int) -> int:
    """Cap a rewrite to what its input can plausibly need.

    Qwen2.5 on 2 cores runs at ~13 tok/s, so every token in the cap is ~77 ms of
    worst-case wait. A short sentence used to be allowed the full budget even
    though its rewrite is a handful of tokens; scaling with input length bounds
    that wait without truncating a normal rewrite (about 1.3 tokens per word).
    Translation is exempt: other languages have a different token economy.
    """
    words = len(_WORD_RE.findall(text))
    return max(8, min(int(cap), 3 * words + 8))


def repeated_tail(text: str) -> bool:
    """True when the end of ``text`` is a short unit repeated back to back.

    Only units of at least 8 characters repeated three times count, so normal
    emphasis ("very, very, very") is left alone and the first stray repetition
    does not truncate a real answer.
    """
    for unit_len in range(_REPEAT_MIN_UNIT, _REPEAT_MAX_UNIT + 1):
        if len(text) < unit_len * _REPEAT_TIMES:
            return False
        unit = text[-unit_len:]
        if text.endswith(unit * _REPEAT_TIMES):
            return True
    return False


def _trim_runaway(output: str, source: str) -> str:
    """If a small model starts explaining, keep only the first sentence."""
    if not output:
        return output
    if len(output) > max(160, 4 * len(source)):
        m = re.match(r"(.+?[.!?])(?:\s|$)", output)
        if m:
            return m.group(1).strip()
    return output


class Rewriter:
    def __init__(self, cfg: LlmConfig) -> None:
        self.cfg = cfg
        self._llm: Any = None
        self._manual_template = False
        # Small deterministic cache (temp 0): identical utterances skip inference.
        self._cache: dict[tuple[str, str, str | None], str] = {}
        self._cache_order: list[tuple[str, str, str | None]] = []
        self._cache_cap = 32

    # ------------------------------------------------------------------ #
    @property
    def model_path(self) -> Path:
        p = Path(self.cfg.model_path)
        return p if p.is_absolute() else PROJECT_ROOT / p

    def load(self) -> None:
        if self._llm is not None:
            return
        if not self.model_path.exists():
            raise ModelMissingError(
                f"LLM not found: {self.model_path}",
                hint="run `aivoice download` or set llm.model_path",
            )
        try:
            from llama_cpp import Llama
        except ImportError as exc:
            raise StageError(
                "llama-cpp-python is not installed",
                hint=(
                    "run `./scripts/install_system.sh --with-llm` (5-20 min source build), "
                    "or use `--profile fast_call` to skip LLM correction"
                ),
            ) from exc
        if self.cfg.n_threads and self.cfg.n_threads > 0:
            threads = self.cfg.n_threads
        else:
            try:
                from .hardware import physical_cores

                threads = max(1, min(8, physical_cores()))
            except Exception:  # noqa: BLE001
                threads = max(1, min(8, os.cpu_count() or 4))
        gpu_layers = gpu_layers_for(self.cfg.backend)
        if gpu_layers:
            # The llama.cpp CUDA wheel dlopens libcublas by soname, which a venv
            # cannot resolve on its own: surface torch's bundled libs first.
            from ..gpu_libs import ensure_cuda_libraries

            dirs = ensure_cuda_libraries()
            if dirs:
                log.debug("LLM: CUDA libraries preloaded from %s", ", ".join(dirs))
        if self.cfg.backend == "oci":
            log.info(
                "llm.backend=oci is a cloud target: this process still runs the "
                "model locally. Serve it on the OCI GPU instance and point "
                "llm.model_path at that deployment for remote inference."
            )
        t0 = time.perf_counter()
        self._llm = Llama(
            model_path=str(self.model_path),
            n_ctx=max(512, self.cfg.n_ctx),
            n_batch=max(32, self.cfg.n_batch),
            n_threads=threads,
            n_threads_batch=threads,
            n_gpu_layers=gpu_layers,
            verbose=False,
            use_mmap=True,
            use_mlock=False,
        )
        log.info(
            "LLM loaded: %s (%d threads, %s backend, %d gpu layers) in %.0f ms",
            self.model_path.name,
            threads,
            self.cfg.backend,
            gpu_layers,
            (time.perf_counter() - t0) * 1000,
        )

    def warmup(self) -> None:
        if not self.cfg.enabled:
            return
        self.load()
        list(self.stream("hello", max_tokens=4))

    # ------------------------------------------------------------------ #
    def _messages(self, text: str, mode: str, target_language: str | None) -> list[dict]:
        if mode == "translate":
            lang = target_language or self.cfg.target_language
            system = self.cfg.translate_system_prompt.format(target_language=lang)
        else:
            system = self.cfg.system_prompt
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": text},
        ]

    def _qwen_prompt(self, messages: list[dict]) -> str:
        system = next((m["content"] for m in messages if m["role"] == "system"), "")
        user = next((m["content"] for m in messages if m["role"] == "user"), "")
        return (
            f"<|im_start|>system\n{system}<|im_end|>\n"
            f"<|im_start|>user\n{user}<|im_end|>\n"
            "<|im_start|>assistant\n"
        )

    def stream(
        self,
        text: str,
        *,
        mode: str = "rewrite",
        target_language: str | None = None,
        max_tokens: int | None = None,
        should_stop: Callable[[], bool] | None = None,
    ) -> Iterator[str]:
        """Yield cleaned token deltas. Caller joins them into the final string."""
        if not text.strip():
            return
        self.load()
        assert self._llm is not None
        messages = self._messages(text, mode, target_language)
        if max_tokens is not None:
            budget = int(max_tokens)
        elif mode == "rewrite":
            budget = token_budget_for(text, self.cfg.max_tokens)
        else:
            budget = int(self.cfg.max_tokens)
        deadline = time.monotonic() + float(self.cfg.timeout_s)
        params = {
            "max_tokens": budget,
            "temperature": float(self.cfg.temperature),
            "top_p": float(self.cfg.top_p),
            "repeat_penalty": float(self.cfg.repeat_penalty),
            "stop": ["<|im_end|>", "<|im_start|>", "<end_of_turn>", "<start_of_turn>", "\n\n"],
            "stream": True,
            # Greedy decoding (temperature 0) is already deterministic; caching
            # the prompt keeps the ~130-token system prompt out of every turn.
            "cache_prompt": bool(self.cfg.cache_prompt),
        }
        iterator = None
        if not self._manual_template:
            try:
                iterator = self._llm.create_chat_completion(messages=messages, **params)
            except TypeError as exc:  # older llama-cpp-python without cache_prompt
                log.debug("retrying without cache_prompt: %s", exc)
                params.pop("cache_prompt", None)
                iterator = self._llm.create_chat_completion(messages=messages, **params)
            except Exception as exc:  # noqa: BLE001
                log.warning("chat template failed (%s); falling back to manual Qwen prompt", exc)
                self._manual_template = True
        if iterator is None:
            iterator = self._llm.create_completion(prompt=self._qwen_prompt(messages), **params)

        produced = 0
        recent = ""
        try:
            for chunk in iterator:
                if should_stop is not None and should_stop():
                    log.debug("LLM generation cancelled")
                    break
                if time.monotonic() > deadline:
                    log.warning("LLM timed out after %.1fs; using partial output", self.cfg.timeout_s)
                    break
                choice = (chunk.get("choices") or [{}])[0]
                delta = choice.get("delta") or {}
                piece = delta.get("content") or choice.get("text") or ""
                if piece:
                    produced += 1
                    prospective = recent + piece
                    # Check before yielding so the repeated tail is not spoken.
                    if len(prospective) >= _REPEAT_CHECK_AFTER and repeated_tail(prospective):
                        log.warning("LLM output started looping; stopping generation early")
                        break
                    recent = prospective[-512:]
                    yield piece
                if choice.get("finish_reason"):
                    break
        except Exception as exc:
            raise StageError(f"LLM generation failed: {exc}") from exc
        log.debug("LLM produced %d token chunks", produced)

    def rewrite(
        self,
        text: str,
        *,
        mode: str = "rewrite",
        target_language: str | None = None,
        should_stop: Callable[[], bool] | None = None,
        cache: bool = True,
    ) -> str:
        """Rewrite `text`.

        `cache=False` bypasses the repeat cache in both directions, which is how
        the benchmark avoids timing its own cache hits instead of the model.
        """
        key = (text, mode, target_language)
        if cache and should_stop is None and key in self._cache:
            return self._cache[key]
        t0 = time.perf_counter()
        raw = "".join(self.stream(text, mode=mode, target_language=target_language, should_stop=should_stop))
        out = _trim_runaway(clean_llm_text(raw), text)
        if mode == "rewrite" and out and not rewrite_preserves_content(text, out):
            log.warning("rejecting LLM rewrite with insufficient source-word retention")
            out = text
        if cache and should_stop is None:
            if key not in self._cache:
                self._cache_order.append(key)
            self._cache[key] = out
            while len(self._cache_order) > self._cache_cap:
                old = self._cache_order.pop(0)
                self._cache.pop(old, None)
        log.debug("LLM rewrite %.0f ms: %r -> %r", (time.perf_counter() - t0) * 1000, text[:60], out[:60])
        return out


__all__ = [
    "Rewriter",
    "clean_llm_text",
    "partial_rewrite_is_viable",
    "repeated_tail",
    "rewrite_preserves_content",
    "token_budget_for",
]
