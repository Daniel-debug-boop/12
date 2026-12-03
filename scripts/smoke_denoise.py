#!/usr/bin/env python3
"""Synthetic-spectrum smoke test for the denoiser. Not a WER benchmark.

The signal is a harmonic tone pattern, not speech, and there is no transcript, so
this script makes **no accuracy claim**: it checks that the denoiser runs on the
expected input, reduces the noise it was given, and stays in its latency budget.
A synthetic tone scored against a fixed sentence is not a word error rate, which
is why the real measurement lives in ``scripts/bench_wer_corpus.py`` (real
recordings, published transcripts, real Whisper).

Reports, per SNR: measured input SNR, measured output SNR (both against the
clean synthetic reference), SNR improvement, denoise time per 3 s block and the
real-time factor.

Run:
    python scripts/smoke_denoise.py
"""

from __future__ import annotations

import argparse
import math
import time

import numpy as np

from aivoice.audio.reliability import mix_snr
from aivoice.config import DenoiseConfig
from aivoice.stages.denoise import Denoiser

SNR_LEVELS = (-10.0, -5.0, 0.0, 5.0, 10.0, 15.0, 20.0)
SAMPLE_RATE = 16_000
DURATION_S = 3.0


def _synth_speech(sr: int, seconds: float) -> np.ndarray:
    """Synthetic voiced pattern: harmonics with a syllable-rate envelope."""
    n = int(sr * seconds)
    t = np.arange(n) / sr
    signal = np.zeros(n)
    for harmonic in range(1, 6):
        signal += 0.5 / harmonic * np.sin(2 * np.pi * 120.0 * harmonic * t)
    signal *= 0.5 + 0.5 * np.sin(2 * np.pi * 3.0 * t)
    signal /= np.max(np.abs(signal)) + 1e-9
    return signal.astype(np.float32)


def _noise(n: int, *, seed: int = 20251203) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(0.0, 0.1, n).astype(np.float32)


def _snr_db(clean: np.ndarray, other: np.ndarray) -> float:
    """Speech-to-residual ratio, i.e. what is left after removing the reference."""
    n = min(clean.size, other.size)
    if n == 0:
        return float("nan")
    residual = other[:n].astype(np.float64) - clean[:n].astype(np.float64)
    signal_power = float(np.mean(clean[:n].astype(np.float64) ** 2)) + 1e-20
    noise_power = float(np.mean(residual ** 2)) + 1e-20
    return 10.0 * math.log10(signal_power / noise_power)


def run(snr_levels=SNR_LEVELS) -> list[dict[str, float]]:
    speech = _synth_speech(SAMPLE_RATE, DURATION_S)
    noise = _noise(speech.size)
    denoiser = Denoiser(DenoiseConfig(backend="spectral", strength=0.8))
    denoiser.warmup()

    rows: list[dict[str, float]] = []
    for snr in snr_levels:
        mixed = mix_snr(speech, noise, snr)
        t0 = time.perf_counter()
        enhanced = denoiser.process(mixed, SAMPLE_RATE)
        elapsed = time.perf_counter() - t0
        rows.append(
            {
                "snr_db": snr,
                "input_snr_db": _snr_db(speech, mixed),
                "output_snr_db": _snr_db(speech, enhanced),
                "denoise_ms": elapsed * 1000.0,
                "rtf": elapsed / DURATION_S,
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthetic denoiser smoke test")
    parser.add_argument("--snr", type=float, nargs="*", default=list(SNR_LEVELS))
    args = parser.parse_args()

    rows = run(tuple(args.snr))
    print(
        "\nSYNTHETIC SIGNAL SMOKE TEST: harmonic tone pattern, no transcript."
        "\nThese are not word error rates and say nothing about speech accuracy."
        "\nFor real WER use scripts/bench_wer_corpus.py (real corpus, real Whisper).\n"
    )
    print("target SNR  measured in  measured out  improvement  denoise(ms)  RTF")
    print("----------  -----------  ------------  -----------  -----------  -----")
    for row in rows:
        improvement = row["output_snr_db"] - row["input_snr_db"]
        print(
            f"{row['snr_db']:+9.1f}  {row['input_snr_db']:+10.2f}  "
            f"{row['output_snr_db']:+11.2f}  {improvement:+10.2f}  "
            f"{row['denoise_ms']:11.1f}  {row['rtf']:5.2f}"
        )


if __name__ == "__main__":
    main()
