"""Stage 3 - grammar/translation with Gemma 3 1B (llama.cpp, Q4_K_M, CPU).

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

from ..config import PROJECT_ROOT, LlmConfig, gpu_layers_for
from ..errors import ModelMissingError, StageError

log = logging.getLogger(__name__)

_FEWSHOT = ""  # kept for backwards compatibility with older configs
_WORD_RE = re.compile(r"[^\W_]+(?:['’][^\W_]+)?", re.UNICODE)
_MIN_REWRITE_COVERAGE = 0.78
# A 1B model that loses the plot loops until it hits `max_tokens`: at ~13 tok/s
# that is seconds of pure wait for text that will be rejected anyway.
_REPEAT_MIN_UNIT = 8
_REPEAT_TIMES = 3
_REPEAT_CHECK_AFTER = 40
_REPEAT_MAX_UNIT = 64


def clean_llm_text(text: str) -> str:
    """Strip chat scaffolding, labels, markdown and stray quotes."""
    t = (text or "").strip()
    t = re.split(r"<start_of_turn>|<end_of_turn>", t)[0]
    t = re.sub(r"^\s*(?:rewritten|output|translation|answer|result)\s*[:\-]\s*", "", t, flags=re.IGNORECASE)
    t = re.sub(r"^\s*(?:sure|certainly|of course|here(?:'s| is)[^:]*:)\s*[,!.]?\s*", "", t, flags=re.IGNORECASE)
    t = re.sub(r"[*_`#>]+", "", t)
    t = re.sub(r"\s+", " ", t).strip()
    if len(t) >= 2 and t[0] in "\"'“”" and t[-1] in "\"'“”":
        t = t[1:-1].strip()
    return t


def rewrite_preserves_content(source: str, output: str) -> bool:
    """Reject rewrites that drop too many source words."""
    source_words = Counter(word.casefold() for word in _WORD_RE.findall(source))
    if not source_words:
        return bool(output.strip())
    output_words = Counter(word.casefold() for word in _WORD_RE.findall(output))
    retained = sum((source_words & output_words).values())
    return retained / sum(source_words.values()) >= _MIN_REWRITE_COVERAGE


def token_budget_for(text: str, cap: int) -> int:
    """Cap a rewrite to what its input can plausibly need.

    Gemma on 2 cores runs at ~13 tok/s, so every token in the cap is ~77 ms of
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
        self._llm = None
        self._manual_template = False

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
        threads = self.cfg.n_threads or max(1, min(8, os.cpu_count() or 4))
        gpu_layers = gpu_layers_for(self.cfg.backend)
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

    def _gemma_prompt(self, messages: list[dict]) -> str:
        system = next((m["content"] for m in messages if m["role"] == "system"), "")
        user = next((m["content"] for m in messages if m["role"] == "user"), "")
        return (
            f"<start_of_turn>user\n{system}\n\n{user}<end_of_turn>\n"
            "<start_of_turn>model\n"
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
            "stop": ["<end_of_turn>", "<start_of_turn>", "\n\n"],
            "stream": True,
        }
        iterator = None
        if not self._manual_template:
            try:
                iterator = self._llm.create_chat_completion(messages=messages, **params)
            except Exception as exc:  # noqa: BLE001
                log.warning("chat template failed (%s); falling back to manual Gemma prompt", exc)
                self._manual_template = True
        if iterator is None:
            iterator = self._llm.create_completion(prompt=self._gemma_prompt(messages), **params)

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
    ) -> str:
        t0 = time.perf_counter()
        raw = "".join(self.stream(text, mode=mode, target_language=target_language, should_stop=should_stop))
        out = _trim_runaway(clean_llm_text(raw), text)
        if mode == "rewrite" and out and not rewrite_preserves_content(text, out):
            log.warning("rejecting LLM rewrite with insufficient source-word retention")
            out = text
        log.debug("LLM rewrite %.0f ms: %r -> %r", (time.perf_counter() - t0) * 1000, text[:60], out[:60])
        return out


__all__ = [
    "Rewriter",
    "clean_llm_text",
    "repeated_tail",
    "rewrite_preserves_content",
    "token_budget_for",
]
