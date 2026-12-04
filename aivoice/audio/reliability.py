"""Helpers for the real-world audio reliability benchmark.

Everything here is model-free and deterministic so it can be unit-tested
without downloading weights or touching a sound card.  The CLI harness
(``scripts/bench_audio_reliability.py``) composes these into runs and adds
the optional STT/TTS stages.

Concepts
--------
* A *condition* is a named acoustic situation (``quiet``, ``street``, ``fan``,
  ``overlapping_voices``).  ``mix_for_condition`` turns a clean speech clip
  plus a noise clip into the audio the pipeline would actually receive.
* A *distance* is simulated by gain + high-frequency attenuation (farther
  source = quieter + duller), not by re-synthesis, so the same source clip
  covers near/mid/far without new recordings.
* *Dropped audio* is measured as the number of late blocks reported by
  :class:`aivoice.audio.sim.SimulatedMic` when a paced stream is consumed.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from .noizeus import word_error_rate as _wer
from .vad import VadConfig, segment_array

try:
    import scipy.signal as _scipy_signal
except Exception:  # noqa: BLE001, pragma: no cover
    _scipy_signal = None


@dataclass(frozen=True)
class ConditionSpec:
    name: str
    snr_db: float | None  # None => use the noise as-is / no mixing
    description: str


CONDITIONS: dict[str, ConditionSpec] = {
    "quiet": ConditionSpec("quiet", None, "Clean speech, no added noise (quiet room)."),
    "street": ConditionSpec("street", 10.0, "Street noise mixed at 10 dB SNR."),
    "fan": ConditionSpec("fan", 5.0, "Fan/AC noise mixed at 5 dB SNR."),
    "overlapping_voices": ConditionSpec("overlapping_voices", 0.0, "Two speakers overlapping (babble) at 0 dB SNR."),
    "car": ConditionSpec("car", 0.0, "Car noise at 0 dB SNR."),
}


DISTANCE_GAINS: dict[str, float] = {
    "near": 1.0,
    "mid": 0.5,
    "far": 0.25,
}

DISTANCE_LOWPASS_HZ: dict[str, float | None] = {
    "near": None,
    "mid": 6000.0,
    "far": 3000.0,
}


def _rms(audio: np.ndarray) -> float:
    if audio.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.asarray(audio, dtype=np.float64) ** 2)))


def mix_snr(speech: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    """Mix ``noise`` under ``speech`` at ``snr_db`` (speech/noise power ratio)."""
    speech = np.asarray(speech, dtype=np.float32).reshape(-1)
    noise = np.asarray(noise, dtype=np.float32).reshape(-1)
    if noise.size == 0:
        return speech.copy()
    # Tile/trim noise to the speech length.
    if noise.size < speech.size:
        reps = math.ceil(speech.size / noise.size)
        noise = np.tile(noise, reps)[: speech.size]
    else:
        noise = noise[: speech.size]
    speech_rms = _rms(speech)
    noise_rms = _rms(noise)
    if noise_rms == 0 or speech_rms == 0:
        return speech.copy()
    target_noise_rms = speech_rms / (10 ** (snr_db / 20.0))
    scale = target_noise_rms / noise_rms
    mixed = speech.astype(np.float64) + scale * noise.astype(np.float64)
    peak = float(np.max(np.abs(mixed))) if mixed.size else 0.0
    if peak > 0.99:
        mixed = mixed * (0.99 / peak)
    return mixed.astype(np.float32)


def apply_distance(
    audio: np.ndarray,
    *,
    gain: float = 1.0,
    lowpass_hz: float | None = None,
    sample_rate: int = 16_000,
) -> np.ndarray:
    """Simulate microphone distance: gain + optional low-pass."""
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    out = audio.astype(np.float64) * float(gain)
    if lowpass_hz is not None and _scipy_signal is not None:
        # Butterworth low-pass; fall back to gain-only if scipy unavailable.
        try:
            sos = _scipy_signal.butter(4, lowpass_hz, btype="low", fs=sample_rate, output="sos")
            out = _scipy_signal.sosfilt(sos, out)
        except Exception:  # noqa: BLE001, S110
            pass
    peak = float(np.max(np.abs(out))) if out.size else 0.0
    if peak > 0.99:
        out = out * (0.99 / peak)
    return out.astype(np.float32)


def overlap_voices(
    speech_a: np.ndarray,
    speech_b: np.ndarray,
    *,
    offset_s: float = 0.0,
    sample_rate: int = 16_000,
) -> np.ndarray:
    """Mix two speech streams with a time offset (overlapping voices)."""
    a = np.asarray(speech_a, dtype=np.float32).reshape(-1)
    b = np.asarray(speech_b, dtype=np.float32).reshape(-1)
    offset = int(offset_s * sample_rate)
    total = max(a.size, b.size + offset)
    out = np.zeros(total, dtype=np.float64)
    out[: a.size] += a.astype(np.float64)
    start = max(0, offset)
    end = start + b.size
    if end > out.size:
        out = np.pad(out, (0, end - out.size))
    out[start:end] += b.astype(np.float64)
    peak = float(np.max(np.abs(out))) if out.size else 0.0
    if peak > 0.99:
        out = out * (0.99 / peak)
    return out.astype(np.float32)


def inject_dropout(
    audio: np.ndarray,
    *,
    at_s: float,
    duration_s: float,
    sample_rate: int = 16_000,
) -> np.ndarray:
    """Zero out a segment to simulate an interruption/dropout."""
    audio = np.asarray(audio, dtype=np.float32).copy().reshape(-1)
    start = int(at_s * sample_rate)
    end = min(audio.size, start + int(duration_s * sample_rate))
    if start < audio.size and end > start:
        audio[start:end] = 0.0
    return audio


def mix_for_condition(
    speech: np.ndarray,
    noise: np.ndarray | None,
    condition: str,
    *,
    distance: str = "near",
    sample_rate: int = 16_000,
    second_speech: np.ndarray | None = None,
) -> np.ndarray:
    """Build the audio for one (condition, distance) cell."""
    speech = np.asarray(speech, dtype=np.float32).reshape(-1)
    spec = CONDITIONS.get(condition)
    snr = spec.snr_db if spec is not None else None
    if condition == "overlapping_voices" and second_speech is not None:
        base = overlap_voices(speech, second_speech, offset_s=0.3, sample_rate=sample_rate)
        # Keep the benchmark audio the same length as the primary speech.
        if base.size > speech.size:
            base = base[: speech.size]
        elif base.size < speech.size:
            base = np.pad(base, (0, speech.size - base.size))
    elif condition == "quiet" or noise is None:
        base = speech.copy()
    else:
        base = mix_snr(speech, noise, snr if snr is not None else 10.0)
    gain = DISTANCE_GAINS.get(distance, 1.0)
    lp = DISTANCE_LOWPASS_HZ.get(distance)
    return apply_distance(base, gain=gain, lowpass_hz=lp, sample_rate=sample_rate)


def compute_wer(reference: str, hypothesis: str) -> float:
    return _wer(reference, hypothesis)


def measure_lag(
    audio: np.ndarray,
    *,
    sample_rate: int = 16_000,
    block_ms: int = 32,
    speed: float = 1.0,
    consumer: Callable[[np.ndarray], None] | None = None,
) -> dict[str, float | int]:
    """Feed ``audio`` through a SimulatedMic and report dropped/lag stats."""
    from .sim import SimulatedMic

    received_frames = {"n": 0}

    def default_consumer(frame: np.ndarray) -> None:
        received_frames["n"] += 1

    cb = consumer or default_consumer
    mic = SimulatedMic(
        audio, sample_rate=sample_rate, block_ms=block_ms, on_frame=cb, speed=speed, realtime=True
    ).start()
    mic.join(timeout=600.0)
    mic.stop()
    stats = mic.stats
    return {
        "frames": int(stats.frames),
        "samples": int(stats.samples),
        "late_blocks": int(stats.late_blocks),
        "max_lag_ms": float(stats.max_lag_ms),
        "callback_errors": int(stats.callback_errors),
        "elapsed_s": float(stats.elapsed_s),
    }


def measure_e2e_latency(
    audio: np.ndarray,
    transcribe: Callable[[np.ndarray], str | None],
    *,
    sample_rate: int = 16_000,
) -> dict[str, object]:
    """Measure microphone -> first transcript latency through VAD + STT.

    Segments ``audio`` with the energy VAD (always available, no model) and
    transcribes the first utterance. Times from the start of processing to the
    first completed transcript, i.e. the upstream portion of the live pipeline
    (VAD segmentation + STT). TTS first-audio requires a synthesiser model and
    is validated on hardware.
    """
    import time

    cfg = VadConfig(backend="energy")
    t0 = time.perf_counter()
    try:
        segments = segment_array(audio, sample_rate, cfg)
    except Exception as exc:  # noqa: BLE001
        return {"segments": 0, "latency_s": None, "error": str(exc), "transcript": None}
    transcript = None
    seg_count = len(segments)
    if segments:
        transcript = transcribe(segments[0].audio)
    latency = time.perf_counter() - t0
    return {
        "segments": seg_count,
        "first_segment_s": float(segments[0].start_s) if segments else None,
        "latency_s": float(latency),
        "transcript": transcript,
    }

@dataclass
class RunResult:
    condition: str
    distance: str
    snr_db: float | None
    wer: float | None = None
    transcript: str = ""
    reference: str = ""
    latency_s: float | None = None
    frames: int = 0
    late_blocks: int = 0
    max_lag_ms: float = 0.0
    dropped_audio_s: float = 0.0
    peak_rss_mb: float = 0.0
    peak_cpu: float = 0.0
    errors: list[str] = field(default_factory=list)
    recovered: bool = True

    def as_dict(self) -> dict[str, object]:
        return {
            "condition": self.condition,
            "distance": self.distance,
            "snr_db": self.snr_db,
            "wer": self.wer,
            "transcript": self.transcript,
            "reference": self.reference,
            "latency_s": self.latency_s,
            "frames": self.frames,
            "late_blocks": self.late_blocks,
            "max_lag_ms": self.max_lag_ms,
            "dropped_audio_s": self.dropped_audio_s,
            "peak_rss_mb": self.peak_rss_mb,
            "peak_cpu": self.peak_cpu,
            "errors": list(self.errors),
            "recovered": self.recovered,
        }


def _proc_status_mb(field: str) -> float | None:
    """One value from /proc/self/status (MB), or None off Linux."""
    try:
        with open("/proc/self/status", encoding="ascii") as fh:
            for line in fh:
                if line.startswith(field + ":"):
                    return float(line.split()[1]) / 1024.0
    except (OSError, ValueError, IndexError):
        return None
    return None


def current_rss_mb() -> float:
    """Resident set size right now (MB). This is not the peak: it can fall.

    ``/proc`` is the standard-library path (Linux), then psutil (macOS/Windows),
    and only then the kernel high-water mark, which is labelled as such in the
    reports.
    """
    vm = _proc_status_mb("VmRSS")
    if vm is not None:
        return vm
    try:
        import psutil

        return psutil.Process().memory_info().rss / (1024 * 1024)
    except Exception:  # noqa: BLE001
        try:
            import resource

            return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        except Exception:  # noqa: BLE001
            return 0.0


def peak_rss_mb() -> float:
    """Highest RSS the process has reached (MB), from the kernel's high-water mark.

    ``current_rss_mb()`` returns the live value; this never falls, so it is the
    memory a benchmark must report as its ceiling.
    """
    try:
        import resource

        peak = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    except Exception:  # noqa: BLE001
        return current_rss_mb()
    if sys.platform == "darwin":  # ru_maxrss is bytes on macOS, KiB on Linux
        return peak / (1024 * 1024)
    return peak / 1024.0


__all__ = [
    "CONDITIONS",
    "DISTANCE_GAINS",
    "DISTANCE_LOWPASS_HZ",
    "ConditionSpec",
    "RunResult",
    "apply_distance",
    "compute_wer",
    "current_rss_mb",
    "inject_dropout",
    "measure_lag",
    "mix_for_condition",
    "mix_snr",
    "overlap_voices",
    "peak_rss_mb",
]