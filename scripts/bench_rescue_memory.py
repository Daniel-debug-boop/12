#!/usr/bin/env python3
"""Measure the rescue-model cost: RAM, cold load, warm latency, and release.

The pipeline keeps a second Whisper model for uncertain turns. This script
measures, on the real weights, what that costs and whether it is given back:

* baseline process RSS and RSS with only the first-pass model loaded;
* RSS after the rescue model loads (the growth the cache holds);
* cold rescue latency (load + decode) versus warm rescue latency;
* the ``stt.rescue_cache`` policy: ``true`` keeps the model, ``false`` closes
  it after the pass;
* ``Transcriber.close()`` on both models: references dropped, and the RSS the
  process reports afterwards (glibc may keep freed pages; the report prints
  what was measured, not what was hoped).

Run:
    python scripts/bench_rescue_memory.py --json logs/rescue-memory.json
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import os
import platform
import statistics
import time
from pathlib import Path

import numpy as np

from aivoice.audio.reliability import current_rss_mb, peak_rss_mb
from aivoice.audio.wer_corpus import (
    CorpusMissingError,
    deterministic_noise,
    load_corpus,
    read_utterance,
)
from aivoice.config import PROJECT_ROOT, SttConfig
from aivoice.stages.stt import Transcriber

log = logging.getLogger("bench_rescue_memory")


def _path_or_fail(model: str) -> str:
    path = Path(model)
    path = path if path.is_absolute() else PROJECT_ROOT / path
    if not (path.is_dir() and (path / "model.bin").exists()):
        raise SystemExit(
            f"no real Whisper weights at {path}; this script measures real models.\n"
            "  run `python -m aivoice download --only stt`"
        )
    return str(path)


def _speech(corpus: Path, seconds: float = 5.0) -> np.ndarray:
    """First corpus utterance (real speech); seeded noise if no corpus yet."""
    try:
        manifest = load_corpus(corpus)
        audio, _sr = read_utterance(corpus, manifest.utterances[0])
        if audio.size >= int(seconds * 16_000):
            return np.ascontiguousarray(audio[: int(seconds * 16_000)])
        return np.ascontiguousarray(audio)
    except CorpusMissingError:
        log.warning("no corpus at %s; timing with seeded noise instead", corpus)
        return deterministic_noise(int(seconds * 16_000))


def _mean_ms(fn, runs: int) -> float:
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    return round(statistics.mean(times), 1)


def _rss() -> float:
    """Live RSS: unlike ``peak_rss_mb()`` it can fall after a model is freed."""
    gc.collect()
    return round(current_rss_mb(), 1)


def run(
    *,
    model: str | None = None,
    rescue_model: str | None = None,
    corpus: Path = Path("content/wer_corpus"),
    runs: int = 3,
    language: str | None = "en",
) -> dict:
    # Pin the language: with ``auto`` the transcriber upgrades base.en to the
    # multilingual small model when it is installed, which would measure a
    # different model than the one named here.
    base_cfg = SttConfig()
    model_path = _path_or_fail(model or base_cfg.model)
    rescue_path = _path_or_fail(rescue_model or base_cfg.rescue_model or "")
    audio = _speech(corpus)

    baseline = _rss()
    first = Transcriber(
        SttConfig(model=model_path, language=language, rescue_model=None)
    )
    first.load()
    rss_first = _rss()
    first.transcribe(audio, 16_000)
    warm_first_ms = _mean_ms(lambda: first.transcribe(audio, 16_000), runs)

    # Cold rescue: a fresh transcriber per run, so each includes the load.
    cold_ms = []
    rss_rescue = rss_first
    for _ in range(max(1, min(runs, 2))):
        tr = Transcriber(SttConfig(model=rescue_path, language=language,
                                   rescue_model=None, normalize_audio=False))
        t0 = time.perf_counter()
        tr.load()
        tr.transcribe(audio, 16_000)
        cold_ms.append((time.perf_counter() - t0) * 1000.0)
        if rss_rescue == rss_first:
            rss_rescue = _rss()
        tr.close()
    del tr
    rss_after_rescue_close = _rss()

    # Warm rescue: one transcriber, repeated decodes.
    rescue = Transcriber(SttConfig(model=rescue_path, language=language,
                                   rescue_model=None, normalize_audio=False))
    rescue.load()
    rescue.transcribe(audio, 16_000)
    warm_rescue_ms = _mean_ms(lambda: rescue.transcribe(audio, 16_000), runs)
    rescue.close()

    # Policy: cache=false must release the rescue model after a rescue pass.
    noise = deterministic_noise(16_000 * 5)
    policies = {}
    for cache in (False, True):
        tr = Transcriber(
            SttConfig(model=model_path, language=language,
                      rescue_model=rescue_path, rescue_cache=cache)
        )
        tr.load()
        before = _rss()
        # Three uncertain turns: noise decodes to nothing, so each one triggers
        # the rescue pass. The policy must be stable under repetition, not just
        # on the first rescue.
        repeats = []
        for _ in range(3):
            tr.transcribe(noise, 16_000)
            repeats.append({
                "rescue_loaded": tr._rescue_tr is not None,
                "rss_mb": _rss(),
            })
        policies[f"rescue_cache={str(cache).lower()}"] = {
            "rescue_loaded": repeats[-1]["rescue_loaded"],
            "rss_before_mb": before,
            "rss_after_mb": repeats[-1]["rss_mb"],
            "rss_after_each_rescue": [r["rss_mb"] for r in repeats],
            "loaded_after_each_rescue": [r["rescue_loaded"] for r in repeats],
        }
        tr.close()

    # Shutdown: references dropped and RSS after close.
    first.close()
    rss_closed = _rss()
    first_released = first._model is None
    rescue_released = first._rescue_tr is None

    return {
        "benchmark": "rescue-model memory and latency",
        "model": model_path,
        "model_resolved": first._resolve_model(),
        "rescue_model": rescue_path,
        "language": language,
        "runs": runs,
        "speech_seconds": round(audio.size / 16_000, 2),
        "latency_ms": {
            "first_pass_warm": warm_first_ms,
            "rescue_cold_with_load": round(statistics.mean(cold_ms), 1),
            "rescue_warm": warm_rescue_ms,
        },
        "memory_mb": {
            "baseline": baseline,
            "with_first_model": rss_first,
            "with_rescue_model": rss_rescue,
            "rescue_growth": round(rss_rescue - rss_first, 1),
            "after_rescue_close": rss_after_rescue_close,
            "after_shutdown": rss_closed,
            "peak": round(peak_rss_mb(), 1),
        },
        "policy": policies,
        "release": {
            "first_model_released": first_released,
            "rescue_released": rescue_released,
            "note": (
                "references dropped on close(); RSS may stay above baseline when "
                "the allocator keeps freed pages"
            ),
        },
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "cpu_count": os.cpu_count(),
        },
        "measured_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=None, help="first-pass model path")
    parser.add_argument("--rescue-model", default=None, help="rescue model path")
    parser.add_argument("--corpus", default="content/wer_corpus")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--language", default="en",
                        help="pin the decode language (default: en)")
    parser.add_argument("--json", default=None)
    args = parser.parse_args()

    result = run(
        model=args.model,
        rescue_model=args.rescue_model,
        corpus=Path(args.corpus),
        runs=args.runs,
        language=args.language or None,
    )
    memory = result["memory_mb"]
    latency = result["latency_ms"]
    print("\nrescue-model cost on real weights")
    print(f"  model:        {result['model']}")
    print(f"  rescue:       {result['rescue_model']}")
    print(f"  speech:       {result['speech_seconds']} s per decode")
    print("\nlatency (ms)")
    print(f"  first pass warm:            {latency['first_pass_warm']:9.1f}")
    print(f"  rescue cold (load + decode):{latency['rescue_cold_with_load']:9.1f}")
    print(f"  rescue warm:                {latency['rescue_warm']:9.1f}")
    print("\nmemory (RSS MB)")
    for key, value in memory.items():
        if key != "rescue_growth":
            label = "peak (high-water mark)" if key == "peak" else key
            print(f"  {label:<26}{value:9.1f}")
    print(f"  {'rescue_growth':<26}{memory['rescue_growth']:+9.1f}")
    print("\npolicy")
    for name, data in result["policy"].items():
        print(
            f"  {name}: rescue loaded after pass = {data['rescue_loaded']}, "
            f"RSS {data['rss_before_mb']:.0f} -> {data['rss_after_mb']:.0f} MB, "
            f"loaded after each of 3 rescues = {data['loaded_after_each_rescue']}"
        )
    print(
        f"\nrelease on shutdown: first model = "
        f"{result['release']['first_model_released']}, "
        f"rescue = {result['release']['rescue_released']}"
    )
    if args.json:
        path = Path(args.json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"report -> {path}")


if __name__ == "__main__":
    main()
