"""Stage 4 - text-to-speech.

Piper is the default: a 63 MB medium voice runs at RTF ~0.1 on CPU, so a
clause is spoken ~10x faster than with Kokoro and never becomes the turn's
bottleneck. Kokoro-82M ONNX (fp32) remains available for better voices; its
ONNX session is thread-pinned so it does not oversubscribe small CPUs. The
int8 Kokoro graph is deliberately NOT the default: on CPUs without VNNI its
ConvInteger kernels measure ~2.5x slower than fp32. `espeak-ng` is the
emergency fallback so the pipeline still speaks when models are missing.
An optional command backend can handle expressive/long clauses when CPU
headroom is available, while Piper remains the default low-latency path.
"""

from __future__ import annotations

import io
import logging
import math
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..config import PROJECT_ROOT, TtsConfig
from ..errors import ModelMissingError, StageError
from ..text.chunker import split_text

log = logging.getLogger(__name__)

_FADE_S = 0.006
_EXPRESSIVE_CUE = re.compile(r"!+|\?{2,}|\.{3,}|…")
_LOW_LATENCY_PROFILES = {"low_latency", "discord", "game"}


@lru_cache(maxsize=1)
def available_cpu_count() -> int:
    """Return CPUs available to this process, including container CPU quotas."""
    counts: list[int] = []
    try:
        counts.append(len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        pass
    process_cpu_count = getattr(os, "process_cpu_count", None)
    if process_cpu_count is not None:
        counts.append(int(process_cpu_count() or 1))
    else:
        counts.append(os.cpu_count() or 1)

    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()[:2]
        if quota != "max":
            counts.append(max(1, math.floor(int(quota) / int(period))))
    except (OSError, ValueError, ZeroDivisionError):
        try:
            quota = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read_text())
            period = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read_text())
            if quota > 0 and period > 0:
                counts.append(max(1, math.floor(quota / period)))
        except (OSError, ValueError, ZeroDivisionError):
            pass
    return max(1, min(counts))


def postprocess_audio(x: np.ndarray, sample_rate: int, *, peak: float = 0.95) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    if x.size == 0:
        return x
    x = x - float(np.mean(x))
    p = float(np.max(np.abs(x)))
    if p > 0:
        x = x * (peak / p)
    n = min(int(_FADE_S * sample_rate), x.size // 2)
    if n > 1:
        ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
        x[:n] *= ramp
        x[-n:] *= ramp[::-1]
    return np.clip(x, -1.0, 1.0).astype(np.float32)


class Synthesizer:
    def __init__(self, cfg: TtsConfig) -> None:
        self.cfg = cfg
        self.backend = cfg.backend
        self._kokoro = None
        self._piper = None
        self._piper_sr = cfg.sample_rate
        self._lock = threading.Lock()
        self._sr = cfg.sample_rate

    # ------------------------------------------------------------------ #
    def _path(self, p: str) -> Path:
        path = Path(p)
        return path if path.is_absolute() else PROJECT_ROOT / path

    @property
    def available(self) -> bool:
        if self.backend == "none":
            return False
        if self.backend == "espeak":
            return shutil.which("espeak-ng") is not None
        if self.backend == "command":
            return bool(self.cfg.command)
        if self.backend == "piper":
            return (
                self._path(self.cfg.piper_model_path).exists()
                and self._path(self.cfg.piper_config_path).exists()
            )
        return self._path(self.cfg.model_path).exists() and self._path(self.cfg.voices_path).exists()

    def load(self) -> None:
        if self.backend in ("none", "espeak", "command"):
            return
        if self.backend == "piper":
            if self._piper is not None:
                return
            model = self._path(self.cfg.piper_model_path)
            conf = self._path(self.cfg.piper_config_path)
            if model.exists() and conf.exists():
                try:
                    self._load_piper(model, conf)
                    return
                except StageError as exc:
                    log.warning("Piper unavailable (%s); trying Kokoro", exc)
            kokoro, voices = self._path(self.cfg.model_path), self._path(self.cfg.voices_path)
            if kokoro.exists() and voices.exists():
                log.warning("Piper voice missing (%s); falling back to Kokoro", model.name)
                self.backend = "kokoro"
            else:
                raise ModelMissingError(
                    f"TTS files missing: {model.name} / {conf.name}",
                    hint="run `aivoice download` or set tts.backend: kokoro",
                )
        if self._kokoro is not None:
            return
        model, voices = self._path(self.cfg.model_path), self._path(self.cfg.voices_path)
        if not model.exists() or not voices.exists():
            raise ModelMissingError(
                f"TTS files missing: {model.name} / {voices.name}",
                hint="run `aivoice download` or set tts.backend: espeak",
            )
        self._load_kokoro(model, voices)

    def _load_piper(self, model: Path, conf: Path) -> None:
        try:
            from piper import PiperVoice
        except ImportError as exc:  # pragma: no cover
            raise StageError("piper-tts is not installed", hint="pip install piper-tts") from exc
        t0 = time.perf_counter()
        self._piper = PiperVoice.load(str(model), config_path=str(conf), use_cuda=False)
        log.info("TTS loaded: %s (piper) in %.0f ms", model.name, (time.perf_counter() - t0) * 1000)

    def _load_kokoro(self, model: Path, voices: Path) -> None:
        try:
            import onnxruntime as ort
            from kokoro_onnx import Kokoro
            from kokoro_onnx.session import resolve_providers
        except ImportError as exc:  # pragma: no cover
            raise StageError("kokoro-onnx is not installed", hint="pip install -r requirements.txt") from exc
        t0 = time.perf_counter()
        threads = max(1, int(self.cfg.n_threads or 1))
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        opts.log_severity_level = 3
        session = ort.InferenceSession(
            str(model), sess_options=opts, providers=resolve_providers()
        )
        # kokoro-onnx reads this attribute when rebuilding from a session.
        session._model_path = str(model)  # type: ignore[attr-defined]
        self._kokoro = Kokoro.from_session(session, str(voices))
        log.info(
            "TTS loaded: %s (kokoro, %d thread(s)) in %.0f ms",
            model.name, threads, (time.perf_counter() - t0) * 1000,
        )

    def warmup(self) -> None:
        if self.backend in ("none", "command"):
            return
        self.load()
        try:
            self.synthesize("Hi.")
        except Exception as exc:  # noqa: BLE001
            log.warning("TTS warmup failed: %s", exc)

    # ------------------------------------------------------------------ #
    def synthesize(
        self, text: str, *, profile: str = "balanced"
    ) -> tuple[np.ndarray, int]:
        text = (text or "").strip()
        if not text or self.backend == "none":
            return np.zeros(0, dtype=np.float32), self._sr
        if self.backend == "espeak":
            return self._espeak(text)
        if self.backend == "command":
            return self._command(text)
        if self.backend == "piper":
            if self._use_expressive_backend(text, profile):
                log.debug("routing expressive TTS text through configured command backend")
                return self._command(text, command=self.cfg.expressive_command)
            return self._piper_synthesize(text, profile=profile)
        self.load()
        assert self._kokoro is not None
        try:
            with self._lock:
                samples, sr = self._kokoro.create(
                    text,
                    voice=self.cfg.voice,
                    speed=float(self.cfg.speed),
                    lang=self.cfg.lang,
                )
        except Exception as exc:
            raise StageError(
                f"Kokoro synthesis failed: {exc}",
                hint=f"check tts.voice={self.cfg.voice!r} and tts.lang={self.cfg.lang!r}",
            ) from exc
        y = postprocess_audio(np.asarray(samples, dtype=np.float32), int(sr))
        return y, int(sr)

    def synthesize_chunks(
        self, text: str, *, profile: str = "balanced"
    ) -> list[tuple[np.ndarray, int]]:
        """Split overly long text so Kokoro does not degrade on monologues."""
        chunks = split_text(text, min_chars=20, max_chars=self.cfg.max_chars, hard_max=self.cfg.max_chars + 40)
        if not chunks:
            chunks = [text]
        out = []
        for c in chunks:
            audio, sr = self.synthesize(c, profile=profile)
            if audio.size:
                out.append((audio, sr))
        return out

    def _use_expressive_backend(self, text: str, profile: str) -> bool:
        if (
            not self.cfg.expressive_command
            or profile.lower() in _LOW_LATENCY_PROFILES
            or available_cpu_count() < self.cfg.expressive_min_cores
        ):
            return False
        return (
            len(text) >= self.cfg.expressive_min_chars
            or _EXPRESSIVE_CUE.search(text) is not None
        )

    # ------------------------------------------------------------------ #
    def _piper_synthesize(
        self, text: str, *, profile: str = "balanced"
    ) -> tuple[np.ndarray, int]:
        from piper import SynthesisConfig

        self.load()
        if self._piper is None:  # load() may have fallen back to Kokoro
            return self.synthesize(text, profile=profile)
        speed = float(self.cfg.speed) or 1.0
        syn = SynthesisConfig(
            length_scale=1.0 / speed,
            noise_scale=float(self.cfg.piper_noise_scale),
            noise_w_scale=float(self.cfg.piper_noise_w_scale),
            normalize_audio=True,
        )
        parts: list[np.ndarray] = []
        sr = self._piper_sr
        try:
            with self._lock:
                for chunk in self._piper.synthesize(text, syn_config=syn):
                    parts.append(
                        np.frombuffer(chunk.audio_int16_bytes, dtype=np.int16).astype(np.float32)
                        / 32768.0
                    )
                    sr = int(chunk.sample_rate)
        except Exception as exc:
            raise StageError(
                f"Piper synthesis failed: {exc}",
                hint=f"check tts.piper_model_path={self.cfg.piper_model_path!r}",
            ) from exc
        if not parts:
            return np.zeros(0, dtype=np.float32), sr
        self._piper_sr = sr
        y = postprocess_audio(np.concatenate(parts), sr)
        return y, sr

    # ------------------------------------------------------------------ #
    def _command(
        self, text: str, *, command: list[str] | None = None
    ) -> tuple[np.ndarray, int]:
        """Delegate to any external zero-shot cloner.

        The command must write a mono/stereo WAV to `{out}`. `{ref}` is a
        10-second reference clip and `{cache}` is the place to keep the
        pre-computed speaker embedding so later calls skip re-analysis.
        """
        import soundfile as sf

        command = self.cfg.command if command is None else command
        if not command:
            raise StageError("TTS command backend is configured but its command is empty")
        ref = self._path(self.cfg.voice_ref)
        cache = self._path(self.cfg.embedding_cache)
        values = {
            "text": text,
            "out": "",  # filled per call
            "ref": str(ref),
            "cache": str(cache),
            "lang": self.cfg.lang,
            "voice": self.cfg.voice,
        }
        with tempfile.TemporaryDirectory(prefix="aivoice-tts-") as td:
            out = Path(td) / "out.wav"
            values["out"] = str(out)
            try:
                argv = [str(part).format(**values) for part in command]
            except (KeyError, IndexError) as exc:
                raise StageError(f"bad tts.command template: {exc}") from exc
            try:
                proc = subprocess.run(
                    argv, check=False, capture_output=True, timeout=float(self.cfg.command_timeout_s)
                )
            except (OSError, subprocess.SubprocessError) as exc:
                raise StageError(f"tts.command failed to run: {exc}") from exc
            if proc.returncode != 0:
                err = proc.stderr.decode("utf-8", "ignore")[:300]
                raise StageError(f"tts.command exited {proc.returncode}: {err}")
            if not out.exists() or out.stat().st_size < 44:
                raise StageError("tts.command produced no audio", hint=f"expected a WAV at {out}")
            data, sr = sf.read(str(out), dtype="float32", always_2d=True)
        y = postprocess_audio(data.mean(axis=1), int(sr))
        return y, int(sr)

    # ------------------------------------------------------------------ #
    def _espeak(self, text: str) -> tuple[np.ndarray, int]:
        import soundfile as sf

        exe = shutil.which("espeak-ng") or shutil.which("espeak")
        if not exe:
            raise StageError("espeak-ng not installed", hint="sudo apt install espeak-ng")
        lang = self.cfg.lang or "en-us"
        wpm = int(175 * float(self.cfg.speed))
        try:
            proc = subprocess.run(
                [exe, "-v", lang, "-s", str(wpm), "--stdout", text],
                check=False,
                capture_output=True,
                timeout=30,
            )
        except subprocess.SubprocessError as exc:
            raise StageError(f"espeak failed: {exc}") from exc
        if proc.returncode != 0 or not proc.stdout:
            raise StageError(f"espeak failed: {proc.stderr.decode(errors='ignore')[:200]}")
        data, sr = sf.read(io.BytesIO(proc.stdout), dtype="float32", always_2d=True)
        y = postprocess_audio(data.mean(axis=1), int(sr))
        return y, int(sr)


__all__ = ["Synthesizer", "postprocess_audio"]
