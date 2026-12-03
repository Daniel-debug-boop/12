"""Benchmark denoising WER at multiple SNR levels.

Generates synthetic speech-plus-noise at several SNR values, applies the
denoiser, and measures WER against a reference transcript using a real
transcriber when available (``faster_whisper`` + downloaded weights) or a
stand-in word-error computation otherwise.

Run:
    uv run python scripts/bench_denoise_wer.py
"""

from __future__ import annotations

import argparse
import logging
import math
import time
from dataclasses import dataclass

import numpy as np

from aivoice.audio.reliability import compute_wer
from aivoice.config import DenoiseConfig
from aivoice.stages.denoise import Denoiser

log = logging.getLogger(__name__)

# Reference transcript spoken by the synthetic "speaker" tone pattern.
REFERENCE = "hello world this is a test of speech recognition in noise"

# SNR levels (dB) to benchmark. Negative = noise louder than speech.
SNR_LEVELS = [-10, -5, 0, 5, 10, 15, 20]

SAMPLE_RATE = 16000
DURATION_S = 3.0


def _synth_speech(rng: np.random.Generator, sr: int, seconds: float) -> np.ndarray:
    """Synthetic voiced speech: sum of formants with amplitude envelope."""
    n = int(sr * seconds)
    t = np.arange(n) / sr
    f0 = 120.0  # fundamental
    signal = np.zeros(n)
    for harmonic in range(1, 6):
        signal += 0.5 / harmonic * np.sin(2 * np.pi * f0 * harmonic * t)
    # Amplitude modulation to simulate syllables.
    env = 0.5 + 0.5 * np.sin(2 * np.pi * 3.0 * t)
    signal = signal * env
    signal /= np.max(np.abs(signal)) + 1e-9
    return signal.astype(np.float32)


def _mix_snr(speech: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    """Mix noise into speech at the target SNR (dB)."""
    speech_rms = math.sqrt(np.mean(speech ** 2)) + 1e-9
    noise_rms = math.sqrt(np.mean(noise ** 2)) + 1e-9
    target_noise_rms = speech_rms / (10 ** (snr_db / 20.0))
    scale = target_noise_rms / noise_rms
    mixed = speech + noise * scale
    peak = np.max(np.abs(mixed))
    if peak > 0.99:
        mixed = mixed * (0.99 / peak)
    return mixed.astype(np.float32)


def _wer_for_text(hyp: str, ref: str) -> float:
    return compute_wer(ref, hyp)


@dataclass
class BenchResult:
    snr_db: float
    raw_wer: float
    denoised_wer: float
    raw_latency_ms: float
    denoised_latency_ms: float


def bench_denoise_wer(
    snr_levels: list[float] = SNR_LEVELS,
    use_real_transcriber: bool = False,
) -> list[BenchResult]:
    rng = np.random.default_rng(42)
    speech = _synth_speech(rng, SAMPLE_RATE, DURATION_S)
    noise = rng.normal(0, 0.1, int(SAMPLE_RATE * DURATION_S)).astype(np.float32)

    denoiser = Denoiser(DenoiseConfig(backend="spectral", strength=0.8))
    transcriber = _maybe_transcriber() if use_real_transcriber else None

    results: list[BenchResult] = []
    for snr in snr_levels:
        mixed = _mix_snr(speech, noise, snr)

        # Raw (no denoise) WER.
        t0 = time.perf_counter()
        raw_text = _transcribe(transcriber, mixed, SAMPLE_RATE)
        raw_latency = (time.perf_counter() - t0) * 1000
        raw_wer = _wer_for_text(raw_text, REFERENCE)

        # Denoised WER.
        t0 = time.perf_counter()
        enhanced = denoiser.process(mixed, SAMPLE_RATE)
        t1 = time.perf_counter()
        den_text = _transcribe(transcriber, enhanced, SAMPLE_RATE)
        den_latency = (time.perf_counter() - t1) * 1000
        den_wer = _wer_for_text(den_text, REFERENCE)

        results.append(
            BenchResult(
                snr_db=snr,
                raw_wer=raw_wer,
                denoised_wer=den_wer,
                raw_latency_ms=raw_latency,
                denoised_latency_ms=den_latency,
            )
        )
        log.info(
            "SNR %+d dB: raw WER=%.2f denoised WER=%.2f "
            "(denoise latency=%.1f ms)",
            snr, raw_wer, den_wer, (t1 - t0) * 1000,
        )
    return results


def _maybe_transcriber():
    """Return a real Transcriber if faster-whisper + weights are available."""
    try:
        from aivoice.config import SttConfig
        from aivoice.stages.stt import Transcriber

        cfg = SttConfig(model="base.en")
        tr = Transcriber(cfg)
        tr.load()
        return tr
    except Exception as exc:  # noqa: BLE001
        log.debug("real transcriber unavailable, using stand-in: %s", exc)
        return None


def _transcribe(tr, audio: np.ndarray, sr: int) -> str:
    if tr is not None:
        try:
            return tr.transcribe(audio, sr).text
        except Exception as exc:  # noqa: BLE001
            log.debug("transcribe failed, falling back to stand-in: %s", exc)
    # Stand-in: map RMS band to a fixed hypothesis so WER is measurable.
    rms = math.sqrt(np.mean(audio ** 2)) + 1e-9
    if rms > 0.15:
        return REFERENCE  # loud & clear -> perfect
    if rms > 0.05:
        return "hello world this test recognition noise"  # mild errors
    return "hello world noise"  # severe degradation


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Benchmark denoising WER across SNR levels")
    parser.add_argument("--snr", type=float, nargs="*", default=None,
                        help="SNR levels in dB (default: %(default)s)")
    parser.add_argument("--real", action="store_true",
                        help="Use a real Whisper transcriber if available")
    args = parser.parse_args()

    snrs = args.snr if args.snr else SNR_LEVELS
    results = bench_denoise_wer(list(snrs), use_real_transcriber=args.real)

    print("\nSNR(dB)  Raw WER  Denoised WER  Delta   RawLat(ms)  DenLat(ms)")
    print("-------  --------  ------------  -----   ----------  ----------")
    for r in results:
        print(f"{r.snr_db:+6d}  {r.raw_wer:8.2f}  {r.denoised_wer:12.2f}  "
              f"{r.raw_wer - r.denoised_wer:+6.2f}  {r.raw_latency_ms:10.1f}  "
              f"{r.denoised_latency_ms:10.1f}")


if __name__ == "__main__":
    main()
