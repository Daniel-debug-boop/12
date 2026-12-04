"""Stage 1 - denoising.

Default backend is a conservative vectorised spectral-subtraction gate:

* zero extra dependencies, numpy only
* ~2-6 ms for a 3 s utterance on 2 CPU cores
* removes stationary noise (fans, AC hum, road noise) without the 1 GB torch
  install that DeepFilterNet requires
* deliberately conservative: a high gain floor means no frequency bin is
  muted, so consonants survive; speech that is already clean is left alone

DeepFilterNet 3 (`deepfilter` backend) and RNNoise (`rnnoise`) are supported as
opt-in quality upgrades; both degrade gracefully to the spectral gate if their
binaries/modules are missing.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from ..config import DenoiseConfig
from ..errors import StageError

log = logging.getLogger(__name__)

_EPS = 1e-9


def _moving_average(x: np.ndarray, w: int) -> np.ndarray:
    if w <= 1 or x.size < w:
        return x
    c = np.cumsum(np.insert(x.astype(np.float64), 0, 0.0))
    out = (c[w:] - c[:-w]) / w
    left = w // 2
    right = x.size - out.size - left
    if right < 0:
        out = out[: x.size]
        right = 0
    return np.pad(out, (left, right), mode="edge").astype(np.float32)


def dc_block_highpass(x: np.ndarray, sample_rate: int, cutoff_hz: float = 80.0) -> np.ndarray:
    """Vectorised rumble/DC removal (moving-average high-pass)."""
    if x.size == 0 or cutoff_hz <= 0:
        return x
    w = max(3, round(sample_rate / cutoff_hz))
    if w % 2 == 0:
        w += 1
    low = _moving_average(x, w)
    return (x - low).astype(np.float32)


def _smooth_freq(g: np.ndarray, k: int = 3) -> np.ndarray:
    if g.shape[1] < 3:
        return g
    left = np.concatenate([g[:, :1], g[:, :-1]], axis=1)
    right = np.concatenate([g[:, 1:], g[:, -1:]], axis=1)
    return (left + g + right) / 3.0


def spectral_gate(
    x: np.ndarray,
    sample_rate: int,
    *,
    strength: float = 0.5,
    frame: int = 512,
    hop: int = 128,
    noise_percentile: float = 15.0,
    gain_floor: float = 0.3,
) -> np.ndarray:
    """Conservative STFT spectral subtraction.

    The noise spectrum is estimated from the quietest frames, smoothed across
    frequency, and subtracted from the magnitude.  A high ``gain_floor``
    (default 0.3 ≈ -10 dB) guarantees the gate never mutes a bin, so speech
    stays intelligible even on hard noise.
    """
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    n = x.size
    if n < frame * 2:
        return x
    win = np.hanning(frame).astype(np.float32)
    n_frames = 1 + (n - frame) // hop
    idx = np.arange(frame)[None, :] + hop * np.arange(n_frames)[:, None]
    frames = x[idx] * win
    spec = np.fft.rfft(frames, axis=1)
    mag = np.abs(spec).astype(np.float32)

    # Estimate noise from the quietest frames (robust to speech occupying most
    # of the utterance).
    frame_energy = np.mean(mag * mag, axis=1)
    k = max(1, round(noise_percentile / 100.0 * n_frames))
    quiet = np.argsort(frame_energy)[:k]
    noise = np.mean(mag[quiet], axis=0).astype(np.float32)
    noise = _smooth_freq(noise[None, :], 3)[0]
    noise = np.maximum(noise, _EPS)

    gain = np.maximum(mag - float(strength) * noise, 0.0) / (mag + _EPS)
    gain = np.clip(gain, gain_floor, 1.0)
    gain = _smooth_freq(gain, 3)
    # Temporal smoothing to suppress "musical noise" warbling.
    for i in range(1, gain.shape[0]):
        gain[i] = 0.7 * gain[i] + 0.3 * gain[i - 1]

    clean = np.fft.irfft(spec * gain, n=frame, axis=1).astype(np.float32) * win
    out = np.zeros(n + frame, dtype=np.float32)
    norm = np.zeros(n + frame, dtype=np.float32)
    w2 = win * win
    for i in range(n_frames):
        s = i * hop
        out[s : s + frame] += clean[i]
        norm[s : s + frame] += w2
    out = (out / np.maximum(norm, 1e-6)).astype(np.float32, copy=False)
    return out[:n]


def _estimate_snr_db(x: np.ndarray, frame: int = 512) -> float:
    if x.size < frame:
        return 0.0
    n_frames = x.size // frame
    rms = np.sqrt(np.mean(x[: n_frames * frame].reshape(n_frames, frame) ** 2, axis=1) + _EPS)
    noise = float(np.percentile(rms, 10) + _EPS)
    signal = float(np.percentile(rms, 90) + _EPS)
    return 20.0 * np.log10(signal / noise + _EPS)


def apply_agc(
    x: np.ndarray, target_rms_db: float = -20.0, max_gain_db: float = 24.0
) -> np.ndarray:
    if x.size == 0:
        return x
    rms = float(np.sqrt(np.mean(x * x) + _EPS))
    target = 10 ** (target_rms_db / 20.0)
    gain = min(target / rms, 10 ** (max_gain_db / 20.0))
    y = x * gain
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak > 0.99:
        y = np.tanh(y / peak * 1.2) * 0.99
    return y.astype(np.float32)


class Denoiser:
    def __init__(self, cfg: DenoiseConfig) -> None:
        self.cfg = cfg
        self.backend = cfg.backend
        # Last decision, for benchmarks: estimated SNR and whether the gate ran.
        self.last_snr_db = 0.0
        self.last_gated = False
        if self.backend == "rnnoise":
            try:
                import pyrnnoise  # noqa: F401
            except Exception:  # noqa: BLE001
                log.warning("pyrnnoise not installed; using spectral denoiser")
                self.backend = "spectral"
        if self.backend == "deepfilter" and not shutil.which(cfg.deepfilter_cmd):
            log.warning("%s not found; using spectral denoiser", cfg.deepfilter_cmd)
            self.backend = "spectral"

    def process(self, audio: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
        x = np.asarray(audio, dtype=np.float32).reshape(-1)
        self.last_gated = False
        if x.size == 0 or self.backend == "none":
            return x
        if self.backend == "deepfilter":
            try:
                return self._deepfilter(x, sample_rate)
            except Exception as exc:  # noqa: BLE001
                log.warning("deepfilter failed (%s); using spectral", exc)
                self.backend = "spectral"
        if self.backend == "rnnoise":
            try:
                return self._rnnoise(x, sample_rate)
            except Exception as exc:  # noqa: BLE001
                log.warning("rnnoise failed (%s); using spectral", exc)
                self.backend = "spectral"

        snr = _estimate_snr_db(x)
        self.last_snr_db = snr
        # Only gate when there is audible noise. Above the configured
        # threshold the gate hurts: whisper recovers clean speech better than
        # a subtraction stage can. `last_gated` records the decision so a
        # benchmark can attribute a WER delta to the gate or to the bypass.
        if snr < float(self.cfg.bypass_snr_db):
            self.last_gated = True

            x = dc_block_highpass(x, sample_rate, self.cfg.highpass_hz)
            # Noise-adaptive strength: the worse the SNR, the stronger the gate.
            # At -5 dB or worse we use near-max strength; at 10-15 dB we use the
            # configured strength. Between, we interpolate.
            if snr <= 0.0:
                adaptive_strength = min(float(self.cfg.strength) + 0.2, 0.95)
            elif snr < 10.0:
                # Interpolate from (cfg.strength + 0.2) at 0 dB down to
                # cfg.strength at 10 dB.
                adaptive_strength = float(self.cfg.strength) + 0.2 * (10.0 - snr) / 10.0
            else:
                adaptive_strength = float(self.cfg.strength)
            x = spectral_gate(
                x,
                sample_rate,
                strength=min(adaptive_strength, 0.9),
                gain_floor=0.3,
            )
        if self.cfg.agc:
            # Only lift a quiet microphone; never over-boost a healthy signal.
            rms = float(np.sqrt(np.mean(x * x) + _EPS))
            target = 10 ** (self.cfg.target_rms_db / 20.0)
            if rms < target:
                x = apply_agc(x, self.cfg.target_rms_db, self.cfg.max_gain_db)
        return np.clip(x, -1.0, 1.0).astype(np.float32)

    # -- optional backends --------------------------------------------- #
    def _rnnoise(self, x: np.ndarray, sample_rate: int) -> np.ndarray:
        import pyrnnoise

        # pyrnnoise's API differs between releases; support the common shapes.
        if hasattr(pyrnnoise, "RNNoise"):
            den = pyrnnoise.RNNoise(sample_rate)
            return np.asarray(den.process(x), dtype=np.float32)
        if hasattr(pyrnnoise, "process_frame"):
            frame = 480
            out = np.zeros_like(x)
            for i in range(0, x.size - frame, frame):
                out[i : i + frame] = pyrnnoise.process_frame(x[i : i + frame])
            return out
        raise StageError("unsupported pyrnnoise API")

    def _deepfilter(self, x: np.ndarray, sample_rate: int) -> np.ndarray:
        import soundfile as sf

        from ..audio.resample import resample

        with tempfile.TemporaryDirectory(prefix="aivoice-dfn-") as tmp:
            src = Path(tmp) / "in.wav"
            outdir = Path(tmp) / "out"
            outdir.mkdir()
            sf.write(src, x, sample_rate, subtype="FLOAT")
            proc = subprocess.run(
                [self.cfg.deepfilter_cmd, str(src), "-o", str(outdir)],
                check=False,
                capture_output=True,
                text=True,
                timeout=30,
            )
            if proc.returncode != 0:
                raise StageError(f"deepFilter failed: {proc.stderr[-400:]}")
            produced = sorted(outdir.glob("*.wav"))
            if not produced:
                raise StageError("deepFilter produced no output")
            y, sr = sf.read(produced[0], dtype="float32", always_2d=True)
            y = y.mean(axis=1)
            if sr != sample_rate:
                y = resample(y, sr, sample_rate)
            return np.asarray(y, dtype=np.float32)

    def warmup(self) -> None:
        self.process(np.zeros(16000, dtype=np.float32), 16000)


def build_denoiser(cfg: DenoiseConfig) -> Denoiser:
    return Denoiser(cfg)


__all__ = ["Denoiser", "apply_agc", "build_denoiser", "dc_block_highpass", "spectral_gate"]
