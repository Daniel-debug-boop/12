#!/usr/bin/env python3
"""Measure real pipeline latency, memory and CPU on this machine.

This is the baseline the adaptive quality governor must be compared with, so it
runs *before* any governor exists in the path (or with it disabled):

* **cold model loading** (``prepare()``) versus **warm inference** (turns 4+);
* **end-to-end first audio**: speech end -> first synthesised sample, measured
  inside ``process_file`` (``FileResult.timings["first_audio_ms"]``);
* **p50 / p95 / max** of first audio and of the whole turn;
* **RAM** at startup, after the first model load, after a long call (all turns)
  and after ``stop()``, as current and as the kernel high-water mark;
* **CPU utilisation during continuous speech** (process percent samples, and
  percent of the machine);
* **output drift**: least-squares slope of first audio against turn index, so
  a reply that falls further and further behind is a number, not a guess;
* **overload**: ``--load-cpu N`` burns N CPU threads in this process, which is
  the reproducible stand-in for a busy laptop; the same latency and drift are
  reported so the degraded numbers can be compared with the baseline.

Speech is real LibriSpeech; noise is synthetic and seeded; the model is
faster-whisper base.en on CPU/int8, which is the CPU-only path. Models and the
corpus live outside this checkout when it is being kept under a size limit:

    AIVOICE_ROOT=/tmp/aivoice-data python scripts/bench_pipeline_latency.py \\
        --turns 20 --json logs/latency.json
    AIVOICE_ROOT=/tmp/aivoice-data python scripts/bench_pipeline_latency.py \\
        --turns 10 --load-cpu 3 --json logs/latency-overload.json
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import platform
import statistics
import threading
import time
from pathlib import Path

import numpy as np

from aivoice.audio.io import write_wav
from aivoice.audio.reliability import current_rss_mb, mix_snr, peak_rss_mb
from aivoice.audio.wer_corpus import (
    deterministic_noise,
    load_corpus,
    read_utterance,
)
from aivoice.config import PROJECT_ROOT, load_config
from aivoice.pipeline import Pipeline

log = logging.getLogger("bench_latency")


class _CpuLoad:
    """N busy threads: a reproducible overloaded machine on this box."""

    def __init__(self, workers: int) -> None:
        self.workers = max(0, workers)
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []

    def start(self) -> None:
        for i in range(self.workers):
            th = threading.Thread(target=self._burn, name=f"load-{i}", daemon=True)
            th.start()
            self._threads.append(th)

    def _burn(self) -> None:
        value = 0.0
        while not self._stop.is_set():
            for k in range(200_000):
                value += (k * k) % 7
            if value > 1e18:
                value = 0.0

    def stop(self) -> None:
        self._stop.set()
        for th in self._threads:
            th.join(timeout=1.0)


class _CpuSampler:
    def __init__(self, interval: float = 0.2, workers: int = 0) -> None:
        self.interval = interval
        self.workers = workers
        self.samples: list[float] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="cpu-sampler", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def _run(self) -> None:
        try:
            import psutil

            proc = psutil.Process()
            while not self._stop.wait(self.interval):
                self.samples.append(float(proc.cpu_percent()))
        except Exception as exc:  # noqa: BLE001 - CPU numbers are optional
            log.warning("CPU sampling unavailable: %s", exc)

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)

    def summary(self) -> dict[str, float]:
        if not self.samples:
            return {}
        cpus = max(1, os.cpu_count() or 1)
        busy = [s / 100.0 for s in self.samples]
        return {
            "samples": len(self.samples),
            "mean_cpu_percent": round(statistics.mean(busy) * 100.0, 1),
            "p95_cpu_percent": round(float(np.percentile(busy, 95)) * 100.0, 1),
            "max_cpu_percent": round(max(busy) * 100.0, 1),
            "mean_percent_of_machine": round(statistics.mean(busy) * 100.0 / cpus, 1),
            "load_threads": self.workers,
            "cpu_count": cpus,
        }


def _percentiles(values: list[float]) -> dict[str, float]:
    if not values:
        return {}
    a = np.asarray(values, dtype=float)
    return {
        "n": len(values),
        "p50_ms": round(float(np.percentile(a, 50)), 1),
        "p95_ms": round(float(np.percentile(a, 95)), 1),
        "max_ms": round(float(a.max()), 1),
        "mean_ms": round(float(a.mean()), 1),
    }


def _slope_ms_per_turn(values: list[float]) -> float | None:
    if len(values) < 3:
        return None
    x = np.arange(len(values), dtype=float)
    slope, _ = np.polyfit(x, np.asarray(values, dtype=float), 1)
    return round(float(slope), 1)


def _corpus_audio(corpus: Path, turns: int) -> list[tuple[np.ndarray, int, float]]:
    manifest = load_corpus(corpus)
    clips = []
    for index, utt in enumerate(manifest.utterances):
        if len(clips) >= turns:
            break
        audio, sr = read_utterance(corpus, utt)
        noise = deterministic_noise(audio.size, seed=20251203 + index, kind="pink")
        clips.append((mix_snr(audio, noise, 10.0), sr, utt.seconds))
    if not clips:
        raise SystemExit(f"no clips could be read from {corpus}")
    return [clips[i % len(clips)] for i in range(turns)]


def run(
    *,
    turns: int = 20,
    corpus: Path = PROJECT_ROOT / "content" / "wer_corpus",
    load_cpu: int = 0,
    language: str = "en",
    json_path: str | None = None,
) -> dict:
    out_dir = Path("/tmp/aivoice-latency")
    out_dir.mkdir(parents=True, exist_ok=True)
    rss_startup = round(current_rss_mb(), 1)

    cfg = load_config()
    # CPU-only inference, stated rather than inferred: a GPU here would change
    # what these numbers mean.
    cfg.stt.device = "cpu"
    cfg.stt.compute_type = "int8"
    cfg.stt.rescue_model = None  # rescue cost is measured by bench_rescue_memory
    pipe = Pipeline(cfg)
    clips = _corpus_audio(Path(corpus), turns)

    load = _CpuLoad(load_cpu)
    load.start()
    sampler = _CpuSampler(workers=load_cpu)
    sampler.start()
    first_audio: list[float] = []
    turn_ms: list[float] = []
    cold_ms = 0.0
    after_load = rss_startup
    try:
        t0 = time.perf_counter()
        pipe.prepare()
        cold_ms = (time.perf_counter() - t0) * 1000.0
        after_load = round(current_rss_mb(), 1)
        for index, (audio, sr, seconds) in enumerate(clips):
            src = out_dir / f"turn_{index:03d}.wav"
            dst = out_dir / f"turn_{index:03d}.reply.wav"
            write_wav(src, audio, sr)
            result = pipe.process_file(src, dst, language=language)
            if "first_audio_ms" in result.timings:
                first_audio.append(float(result.timings["first_audio_ms"]))
            turn_ms.append(float(result.timings.get("total_ms", 0.0)))
            log.info(
                "turn %d/%d: first audio %s ms, total %s ms (%.2f s speech)",
                index + 1, turns,
                round(first_audio[-1], 1) if first_audio else "-",
                round(turn_ms[-1], 1), seconds,
            )
        rss_long_call = round(current_rss_mb(), 1)
    finally:
        sampler.stop()
        pipe.stop()
        load.stop()
    rss_after_shutdown = round(current_rss_mb(), 1)
    peak = round(peak_rss_mb(), 1)

    warm_first = first_audio[3:] if len(first_audio) > 3 else first_audio
    report = {
        "benchmark": "pipeline latency, memory and CPU (real models, CPU int8)",
        "model": str(cfg.resolve(cfg.stt.model)),
        "language": language,
        "turns": turns,
        "cpu_only": True,
        "cold_vs_warm": {
            "cold_prepare_ms": round(cold_ms, 1),
            "cold_first_turn_ms": round(turn_ms[0], 1) if turn_ms else None,
            "warm_turn_p50_ms": _percentiles(turn_ms[3:] or turn_ms).get("p50_ms"),
        },
        "first_audio_ms": _percentiles(first_audio),
        "warm_first_audio_ms": _percentiles(warm_first),
        "turn_total_ms": _percentiles(turn_ms),
        "drift": {
            "first_audio_slope_ms_per_turn": _slope_ms_per_turn(first_audio),
            "turn_slope_ms_per_turn": _slope_ms_per_turn(turn_ms),
            "first_audio_first_ms": round(first_audio[0], 1) if first_audio else None,
            "first_audio_last_ms": round(first_audio[-1], 1) if first_audio else None,
            "drift_note": (
                "slope near zero means the output does not fall behind over time; "
                "a positive slope is accumulating delay"
            ),
        },
        "memory_mb": {
            "startup": rss_startup,
            "after_cold_load": after_load,
            "after_long_call": rss_long_call,
            "after_shutdown": rss_after_shutdown,
            "peak": peak,
            "note": "current is psutil RSS; peak is the kernel high-water mark",
        },
        "cpu": sampler.summary(),
        "overload": {
            "load_threads": load_cpu,
            "emulated": load_cpu > 0,
            "note": "busy threads in this process, not thermal throttling",
        },
        "rescue": {
            "measured": False,
            "note": "rescue cache is measured by scripts/bench_rescue_memory.py",
        },
        "governor": {
            key: value for key, value in pipe.metrics.counters().items()
            if key.startswith("governor_")
        },
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "cpu_count": os.cpu_count(),
        },
        "measured_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if json_path:
        path = Path(json_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"report -> {path}")
    return report


def _print(report: dict) -> None:
    fa = report["first_audio_ms"]
    tt = report["turn_total_ms"]
    mem = report["memory_mb"]
    print("\ncold vs warm")
    print(f"  cold load (prepare): {report['cold_vs_warm']['cold_prepare_ms']:.1f} ms")
    print(f"  cold first turn:      {report['cold_vs_warm']['cold_first_turn_ms']} ms")
    print(f"  warm turn p50:        {report['cold_vs_warm']['warm_turn_p50_ms']} ms")
    print("\nfirst audio (speech end -> first sample, measured in the turn)")
    print(f"  p50 {fa.get('p50_ms')}  p95 {fa.get('p95_ms')}  max {fa.get('max_ms')}")
    print(f"  warm p50 {report['warm_first_audio_ms'].get('p50_ms')} ms")
    print("\nturn total")
    print(f"  p50 {tt.get('p50_ms')}  p95 {tt.get('p95_ms')}  max {tt.get('max_ms')}")
    print("\nmemory (RSS MB)")
    for key, value in mem.items():
        if key != "note":
            print(f"  {key:<18}{value}")
    print("\ncpu")
    for key, value in report["cpu"].items():
        print(f"  {key:<24}{value}")
    print("\ndrift")
    for key, value in report["drift"].items():
        if key != "drift_note":
            print(f"  {key:<36}{value}")


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--turns", type=int, default=20)
    parser.add_argument("--corpus", default=str(PROJECT_ROOT / "content" / "wer_corpus"))
    parser.add_argument("--load-cpu", type=int, default=0,
                        help="burn N CPU threads to emulate an overloaded machine")
    parser.add_argument("--language", default="en")
    parser.add_argument("--json", default=None)
    args = parser.parse_args()

    report = run(
        turns=args.turns,
        corpus=Path(args.corpus),
        load_cpu=args.load_cpu,
        language=args.language,
        json_path=args.json,
    )
    _print(report)


if __name__ == "__main__":
    main()
