"""Stage 2 - speech to text with faster-whisper (CTranslate2, INT8 on CPU)."""

from __future__ import annotations

import logging
import math
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..config import PROJECT_ROOT, SttConfig
from ..errors import ModelMissingError, StageError
from ..gpu_libs import ensure_cuda_libraries

log = logging.getLogger(__name__)

_KNOWN_MODELS = {"tiny", "tiny.en", "base", "base.en", "small", "small.en", "medium", "large-v3", "distil-large-v3"}

# Confidence mapping: avg_logprob is a natural log probability. A sigmoid centred
# at -1.0 (whisper's typical "good" threshold) with a 0.5 slope maps the
# observed range [-5, 0] to roughly [0.05, 0.95].
_CONFIDENCE_MID = -1.0
_CONFIDENCE_SLOPE = 0.5


@dataclass
class Transcript:
    text: str
    language: str = "en"
    language_prob: float = 0.0
    avg_logprob: float = 0.0
    duration_s: float = 0.0
    latency_ms: float = 0.0
    segments: int = 0

    @property
    def words(self) -> int:
        return len(self.text.split())

    @property
    def confidence(self) -> float:
        """Normalised confidence score in [0, 1] from avg_logprob.

        Uses a sigmoid centred at avg_logprob=-1.0 (whisper's typical
        "reliable" boundary). Higher = more confident the transcript is correct.
        """
        z = (self.avg_logprob - _CONFIDENCE_MID) / _CONFIDENCE_SLOPE
        # Clamp to avoid overflow in math.exp.
        z = max(-50.0, min(50.0, z))
        return 1.0 / (1.0 + math.exp(-z))

    def is_reliable(self, threshold: float = 0.5) -> bool:
        """True when the transcript confidence is at or above ``threshold``."""
        return self.confidence >= threshold


def clean_transcript(text: str) -> str:
    t = (text or "").strip()
    t = re.sub(r"^[-–—•]\s*", "", t)
    t = re.sub(r"\s+", " ", t)
    t = re.sub(r"\s+([,.;:!?])", r"\1", t)
    t = re.sub(r"([,.;:!?])(?=[A-Za-z])", r"\1 ", t)
    return t.strip(" \t\"“”")


def _normalize_audio(x: np.ndarray, target_rms_db: float = -20.0) -> np.ndarray:
    """DC-remove and RMS-normalise so whisper sees a stable level.

    Whisper's decoder is very sensitive to input level: a quiet clip can
    transcribe as silence or hallucination. The pipeline's denoise stage
    already AGCs, but normalising here also covers `aivoice transcribe` on raw
    files and any caller that bypasses denoise.
    """
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    if x.size == 0:
        return x
    # DC removal
    x = x - np.mean(x)
    rms = float(np.sqrt(np.mean(x * x) + 1e-9))
    target = 10 ** (target_rms_db / 20.0)
    gain = target / max(rms, 1e-6)
    # Clamp gain to avoid amplifying pure noise into clipping.
    gain = float(min(gain, 10 ** (24.0 / 20.0)))
    y = x * gain
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak > 0.99:
        y = y * (0.99 / peak)
    return y.astype(np.float32)


def _cuda_devices() -> int:
    """Number of CUDA devices ctranslate2 can use (0 on a CPU-only host)."""
    try:
        import ctranslate2

        return int(ctranslate2.get_cuda_device_count())
    except (ImportError, OSError, RuntimeError) as exc:
        log.debug("ctranslate2 CUDA probe failed: %s", exc)
    return 0


# A message only counts as a CUDA problem when it names CUDA *and* reads like a
# load failure.  Matching on the failure text alone ("cannot be loaded", "failed
# to load") would turn a real decode bug into a silent CPU fallback and hide it.
_CUDA_TOKENS: tuple[str, ...] = (
    "cuda",
    "cublas",
    "cudart",
    "cudnn",
    "nvrtc",
    "libcuda",
    "nvidia",
    "gpu",
)
_CUDA_FAILURE_TOKENS: tuple[str, ...] = (
    "not found",
    "no such file",
    "cannot open shared object",
    "cannot be loaded",
    "could not be loaded",
    "failed to load",
    "unavailable",
    "not available",
    "insufficient",
    "error",
)


def _is_cuda_runtime_error(exc: BaseException) -> bool:
    """True only when a *CUDA* runtime failure is what broke the decode."""
    text = str(exc).lower()
    if not any(token in text for token in _CUDA_TOKENS):
        return False
    return any(token in text for token in _CUDA_FAILURE_TOKENS)


def resolve_runtime(device: str, compute_type: str) -> tuple[str, str]:
    """Resolve ``auto`` device/compute type against the installed GPU.

    ``auto`` picks CUDA + float16 when ctranslate2 sees a GPU and CPU + int8
    otherwise, so a T4 decodes on the GPU instead of idling behind
    ``device: cpu``.  An explicit device or compute type always wins, so
    ``device=cpu`` still forces the CPU.
    """
    dev = (device or "auto").strip().lower()
    comp = (compute_type or "auto").strip().lower()
    if dev == "auto":
        dev = "cuda" if _cuda_devices() > 0 else "cpu"
    if comp == "auto":
        comp = "float16" if dev == "cuda" else "int8"
    return dev, comp


class Transcriber:
    def __init__(self, cfg: SttConfig, *, glossary_prompt: str | None = None) -> None:
        self.cfg = cfg
        self.glossary_prompt = glossary_prompt
        self._model: Any = None
        # What the loaded model actually runs on: ``auto`` may resolve to CUDA
        # and then fall back after the runtime fails to load.
        self._device: str = "cpu"
        self._compute_type: str = "int8"
        self._force_cpu: bool = False
        # Cached rescue transcriber: loaded once on first uncertain utterance and
        # reused for subsequent rescues, avoiding a full Whisper-model reload
        # (seconds of latency, ~150 MB RSS) per turn. Set to None to unload.
        self._rescue_tr: Transcriber | None = None

    def _resolve_model(self) -> str:
        # Multilingual auto-fallback: base.en is English-only. If a non-English
        # language is explicitly requested, or auto-detect is requested and the
        # multilingual sibling is installed, prefer it.
        model = self.cfg.model
        lang = self.cfg.language
        non_english = lang is not None and str(lang).lower() not in ("en", "english", "")
        auto = lang is None
        # Prefer the multilingual small model when it is installed: it is
        # materially more accurate than base on Urdu/Hindi/etc. while keeping
        # the English base.en path untouched for English.
        if auto or non_english:
            small_rel = "models/faster-whisper-small"
            small_path = Path(small_rel)
            small_path = small_path if small_path.is_absolute() else PROJECT_ROOT / small_path
            if small_path.exists() and (
                str(model).endswith(".en")
                or str(model).rstrip("/").endswith("faster-whisper-base")
            ):
                model = small_rel
        if str(model).endswith(".en"):
            alt = str(model)[:-3]  # drop trailing '.en' -> base / small
            alt_path = Path(alt)
            alt_path = alt_path if alt_path.is_absolute() else PROJECT_ROOT / alt_path
            want = non_english or (auto and alt_path.exists())
            if want:
                if alt_path.exists() or alt in _KNOWN_MODELS:
                    if non_english and not alt_path.exists():
                        log.warning(
                            "STT model %s is English-only but language=%r requested; "
                            "multilingual model %s is not installed. Run "
                            "`aivoice download` (multilingual base ships by default) "
                            "or set stt.model manually.",
                            self.cfg.model, lang, alt,
                        )
                    if non_english:
                        log.info("STT: non-English language %r requested; using multilingual model %s", lang, alt)
                    model = alt
                elif non_english:
                    log.warning(
                        "STT model %s is English-only but language=%r requested; "
                        "multilingual model %s is not installed. Run "
                        "`aivoice download` (multilingual base ships by default) or set stt.model manually.",
                        self.cfg.model, lang, alt,
                    )
        p = Path(model)
        p = p if p.is_absolute() else PROJECT_ROOT / p
        if p.exists():
            return str(p)
        if model in _KNOWN_MODELS:
            return model  # faster-whisper downloads from HF
        raise ModelMissingError(
            f"STT model not found: {model}",
            hint="run `aivoice download` (or set stt.model to `base` to auto-download)",
        )

    def load(self) -> None:
        if self._model is not None:
            return
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:  # pragma: no cover
            raise StageError("faster-whisper is not installed", hint="pip install -r requirements.txt") from exc
        model_path = self._resolve_model()
        threads = self.cfg.cpu_threads or max(1, (os.cpu_count() or 4))
        if self._force_cpu:
            device, compute_type = "cpu", "int8"
        else:
            device, compute_type = resolve_runtime(self.cfg.device, self.cfg.compute_type)
        if device == "cuda":
            dirs = ensure_cuda_libraries()
            if dirs:
                log.debug("STT: CUDA libraries preloaded from %s", ", ".join(dirs))
        t0 = time.perf_counter()
        try:
            self._model = WhisperModel(
                model_path,
                device=device,
                compute_type=compute_type,
                cpu_threads=threads,
                num_workers=1,
            )
        except (RuntimeError, OSError, ValueError) as exc:
            # `auto` chose CUDA because ctranslate2 saw a device, but the runtime
            # can still fail to load (a venv without libcublas, a driver
            # mismatch).  The call must go through, so retry on the CPU once.
            if device != "cuda" or not _is_cuda_runtime_error(exc):
                raise StageError(f"could not load STT model: {exc}") from exc
            log.warning("STT: CUDA runtime unavailable (%s); retrying on CPU/int8", exc)
            self._force_cpu = True
            device, compute_type = "cpu", "int8"
            self._model = WhisperModel(
                model_path,
                device=device,
                compute_type=compute_type,
                cpu_threads=threads,
                num_workers=1,
            )
        self._device, self._compute_type = device, compute_type
        log.info("STT loaded: %s (%s/%s, %d threads) in %.0f ms", Path(model_path).name, device, compute_type, threads, (time.perf_counter() - t0) * 1000)

    def _fall_back_to_cpu(self) -> None:
        """Rebuild the model on the CPU after its CUDA runtime failed to load."""
        self._force_cpu = True
        self._model = None
        self.load()

    def warmup(self) -> None:
        self.load()
        self.transcribe(np.zeros(8000, dtype=np.float32))

    def close(self) -> None:
        """Release the Whisper model so a restart does not leak memory.

        CTranslate2 keeps the weights in native memory that Python's GC will not
        reclaim on its own; dropping the reference is what frees it. The
        benchmark creates one pipeline per scene, so this is the difference
        between a flat RSS profile and ~150 MB leaked per turn.
        """
        model = self._model
        self._model = None
        if model is not None:
            unload = getattr(model, "close", None)
            if callable(unload):
                try:
                    unload()
                except Exception:
                    log.debug("model close failed", exc_info=True)
        self.close_rescue()

    def transcribe(
        self,
        audio: np.ndarray,
        sample_rate: int = 16000,
        *,
        language: str | None = None,
        prompt: str | None = None,
    ) -> Transcript:
        self.load()
        x = np.asarray(audio, dtype=np.float32).reshape(-1)
        if x.size == 0:
            return Transcript("", avg_logprob=-5.0)
        if self.cfg.normalize_audio:
            x = _normalize_audio(x, self.cfg.target_rms_db)
        t0 = time.perf_counter()
        lang = language if language is not None else self.cfg.language
        init_prompt = prompt or self.cfg.initial_prompt or self.glossary_prompt
        # Temperature schedule: a single 0.0 retries nothing. A list lets
        # faster-whisper retry with higher temperature when a segment fails its
        # compression-ratio / logprob sanity checks - the main failure mode on
        # noisy audio.
        if self.cfg.temperature_fallback:
            temperature: Any = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
        else:
            temperature = 0.0
        decode = {
            "language": lang,
            "beam_size": max(1, self.cfg.beam_size),
            "best_of": 1,
            "temperature": temperature,
            "vad_filter": self.cfg.vad_filter,
            "condition_on_previous_text": self.cfg.condition_on_previous_text,
            "without_timestamps": True,
            "initial_prompt": init_prompt,
            "no_speech_threshold": self.cfg.no_speech_threshold,
            "compression_ratio_threshold": self.cfg.compression_ratio_threshold,
            "log_prob_threshold": self.cfg.log_prob_threshold,
            "prompt_reset_on_temperature": 0.5,
        }

        def _decode() -> tuple[list[str], list[float], Any]:
            segments, info = self._model.transcribe(x, **decode)
            parts: list[str] = []
            logprobs: list[float] = []
            for seg in segments:
                if seg.text:
                    parts.append(seg.text)
                if getattr(seg, "avg_logprob", None) is not None:
                    logprobs.append(float(seg.avg_logprob))
            return parts, logprobs, info

        try:
            parts, logprobs, info = _decode()
        except Exception as exc:
            # ctranslate2 loads its CUDA libraries lazily, so the first decode is
            # where a venv without libcublas fails.  Rebuild on the CPU and retry
            # rather than dropping the turn.
            if self._device != "cuda" or not _is_cuda_runtime_error(exc):
                raise StageError(f"transcription failed: {exc}") from exc
            log.warning("STT: CUDA decode failed (%s); reloading on CPU/int8", exc)
            self._fall_back_to_cpu()
            try:
                parts, logprobs, info = _decode()
            except Exception as retry_exc:
                raise StageError(f"transcription failed: {retry_exc}") from retry_exc
        latency = (time.perf_counter() - t0) * 1000
        text = clean_transcript(" ".join(parts))
        # No segments or no log-probabilities means the model found nothing
        # reliable: report very low confidence so the pipeline can fall back.
        avg_lp = float(np.mean(logprobs)) if logprobs else -5.0
        first = Transcript(
            text=text,
            language=getattr(info, "language", lang or "en"),
            language_prob=float(getattr(info, "language_probability", 0.0) or 0.0),
            avg_logprob=avg_lp,
            duration_s=x.size / float(sample_rate),
            latency_ms=latency,
            segments=len(parts),
        )
        # Optional rescue pass: only when the first pass is uncertain. Keeps the
        # fast path (base.en) on clean audio; noisy/empty turns pay once more.
        rescue = self.cfg.rescue_model
        if rescue and (not first.text or first.avg_logprob < float(self.cfg.rescue_logprob_threshold)):
            rescue_tr = self._get_rescue_transcriber()
            if rescue_tr is None:
                return first
            try:
                # Disable rescue on the rescue model itself to avoid recursion,
                # and skip re-normalising (x is already normalised).
                t1 = time.perf_counter()
                r2 = rescue_tr.transcribe(x, sample_rate, language=lang, prompt=init_prompt)
                r2.latency_ms = (time.perf_counter() - t1) * 1000
                if r2 is not None and (not first.text or r2.avg_logprob > first.avg_logprob or (not first.text and r2.text)):
                    log.info("STT rescue: %r -> %r (lp %.2f -> %.2f)", first.text[:40], r2.text[:40], first.avg_logprob, r2.avg_logprob)
                    r2.latency_ms = first.latency_ms + r2.latency_ms
                    if not self.cfg.rescue_cache:
                        # Memory-conscious policy: give the rescue model's RAM
                        # back now (r2 holds a plain Transcript, not the model)
                        # and pay the reload on the next uncertain turn.
                        self.close_rescue()
                    return r2
            except Exception as exc:  # noqa: BLE001
                log.warning("STT rescue pass failed: %s", exc)
        return first

    def _get_rescue_transcriber(self) -> Transcriber | None:
        """Lazily load and cache the rescue transcriber for reuse across turns.

        Returns None when the rescue model cannot be loaded (missing weights,
        hardware incompatibility), so the first-pass result stands.
        """
        if self._rescue_tr is not None:
            return self._rescue_tr
        if not self.cfg.rescue_model:
            return None
        try:
            rescue_cfg = SttConfig(
                **{**self.cfg.__dict__, "model": self.cfg.rescue_model,
                   "normalize_audio": False, "rescue_model": None}
            )
            tr = Transcriber(rescue_cfg, glossary_prompt=self.glossary_prompt)
            tr.load()
            self._rescue_tr = tr
            return tr
        except Exception as exc:  # noqa: BLE001
            log.warning("rescue model %s unavailable: %s", self.cfg.rescue_model, exc)
            self._rescue_tr = None
            return None

    def close_rescue(self) -> None:
        """Release the cached rescue transcriber to free its ~150 MB RSS."""
        tr = self._rescue_tr
        self._rescue_tr = None
        if tr is not None:
            try:
                tr.close()
            except Exception:
                log.debug("rescue transcriber close failed", exc_info=True)

    def transcribe_file(self, path: str | Path, sample_rate: int = 16000, *,
                        language: str | None = None) -> Transcript:
        from ..audio.io import read_wav

        audio, sr = read_wav(path, target_rate=sample_rate)
        return self.transcribe(audio, sr, language=language)


__all__ = ["Transcriber", "Transcript", "clean_transcript"]
