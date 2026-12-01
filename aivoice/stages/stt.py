"""Stage 2 - speech to text with faster-whisper (CTranslate2, INT8 on CPU)."""

from __future__ import annotations

import logging
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..config import PROJECT_ROOT, SttConfig
from ..errors import ModelMissingError, StageError

log = logging.getLogger(__name__)

_KNOWN_MODELS = {"tiny", "tiny.en", "base", "base.en", "small", "small.en", "medium", "large-v3", "distil-large-v3"}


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


class Transcriber:
    def __init__(self, cfg: SttConfig, *, glossary_prompt: str | None = None) -> None:
        self.cfg = cfg
        self.glossary_prompt = glossary_prompt
        self._model: Any = None

    def _resolve_model(self) -> str:
        p = Path(self.cfg.model)
        p = p if p.is_absolute() else PROJECT_ROOT / p
        if p.exists():
            return str(p)
        if self.cfg.model in _KNOWN_MODELS:
            return self.cfg.model  # faster-whisper downloads from HF
        raise ModelMissingError(
            f"STT model not found: {self.cfg.model}",
            hint="run `aivoice download` (or set stt.model to `base.en` to auto-download)",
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
        t0 = time.perf_counter()
        self._model = WhisperModel(
            model_path,
            device=self.cfg.device,
            compute_type=self.cfg.compute_type,
            cpu_threads=threads,
            num_workers=1,
        )
        log.info("STT loaded: %s (%s/%s, %d threads) in %.0f ms", Path(model_path).name, self.cfg.device, self.cfg.compute_type, threads, (time.perf_counter() - t0) * 1000)

    def warmup(self) -> None:
        self.load()
        self.transcribe(np.zeros(8000, dtype=np.float32))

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
            return Transcript("")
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
        try:
            segments, info = self._model.transcribe(
                x,
                language=lang,
                beam_size=max(1, self.cfg.beam_size),
                best_of=1,
                temperature=temperature,
                vad_filter=self.cfg.vad_filter,
                condition_on_previous_text=self.cfg.condition_on_previous_text,
                without_timestamps=True,
                initial_prompt=init_prompt,
                no_speech_threshold=self.cfg.no_speech_threshold,
                compression_ratio_threshold=self.cfg.compression_ratio_threshold,
                log_prob_threshold=self.cfg.log_prob_threshold,
                prompt_reset_on_temperature=0.5,
            )
            parts: list[str] = []
            logprobs: list[float] = []
            for seg in segments:
                if seg.text:
                    parts.append(seg.text)
                if getattr(seg, "avg_logprob", None) is not None:
                    logprobs.append(float(seg.avg_logprob))
        except Exception as exc:
            raise StageError(f"transcription failed: {exc}") from exc
        latency = (time.perf_counter() - t0) * 1000
        text = clean_transcript(" ".join(parts))
        return Transcript(
            text=text,
            language=getattr(info, "language", lang or "en"),
            language_prob=float(getattr(info, "language_probability", 0.0) or 0.0),
            avg_logprob=float(np.mean(logprobs)) if logprobs else 0.0,
            duration_s=x.size / float(sample_rate),
            latency_ms=latency,
            segments=len(parts),
        )

    def transcribe_file(self, path: str | Path, sample_rate: int = 16000, *,
                        language: str | None = None) -> Transcript:
        from ..audio.io import read_wav

        audio, sr = read_wav(path, target_rate=sample_rate)
        return self.transcribe(audio, sr, language=language)


__all__ = ["Transcriber", "Transcript", "clean_transcript"]
