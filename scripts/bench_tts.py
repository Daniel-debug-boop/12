#!/usr/bin/env python3
"""Measure TTS latency and real-time factor, and fail when a budget is missed.

    python scripts/bench_tts.py --backend piper --runs 5
    python scripts/bench_tts.py --backend kokoro --rtf-budget 1.0 --json logs/tts.json

Why this exists: on the 2-vCPU target Piper runs at RTF ~0.1 while Kokoro and an
OpenVoice-style command backend are near or above real time. "It works" is not
the question -- what matters is whether synthesis finishes inside the turn, so
this measures the backend the config will actually load, reports p50/p95, and
exits non-zero when the audio takes longer than the budget allows. No audio
device is opened; synthesis writes numpy arrays.

Exit codes: 0 within budget, 3 over the RTF budget, 4 backend unavailable,
5 first clause over the latency budget.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from aivoice.config import load_config
from aivoice.stages.tts import Synthesizer

FIRST_CLAUSE = "Hi, I can hear you clearly now, so let's get started."
PARAGRAPH = (
    "Thanks for joining. The deploy is done, the dashboard is green, and the "
    "only open question is whether the new pricing page ships this week. "
    "I will send the numbers after the meeting so everyone has them."
)


def pct(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, round(q * (len(ordered) - 1))))
    return ordered[idx]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--backend", help="piper | kokoro | espeak | command (default: config)")
    p.add_argument("--voice", help="Kokoro voice (default: config)")
    p.add_argument("--config", help="config YAML (default: built-in defaults)")
    p.add_argument("--runs", type=int, default=3, help="timed runs per text (default 3)")
    p.add_argument(
        "--rtf-budget",
        type=float,
        default=1.0,
        help="max paragraph p95 real-time factor (default 1.0 = must keep up)",
    )
    p.add_argument(
        "--first-clause-budget-ms",
        type=float,
        default=750.0,
        help="max first-clause p95 latency in ms (default 750)",
    )
    p.add_argument("--paragraph", help="long text to time (default: built in)")
    p.add_argument("--json", help="write the measurements to this path")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config(args.config)
    tts = cfg.tts
    if args.backend:
        tts.backend = args.backend
    if args.voice:
        tts.voice = args.voice

    synth = Synthesizer(tts)
    if not synth.available:
        print(
            f"backend {tts.backend!r} is not available: download the model "
            "(`aivoice download`) or install the optional package",
            file=sys.stderr,
        )
        return 4

    t0 = time.perf_counter()
    synth.load()
    load_ms = (time.perf_counter() - t0) * 1000
    synth.synthesize("Hi.")  # first synthesis pays lazy graph/allocation costs

    clause_ms: list[float] = []
    paragraph_ms: list[float] = []
    paragraph_audio_s = 0.0
    for _ in range(max(1, args.runs)):
        t = time.perf_counter()
        audio, _sr = synth.synthesize(FIRST_CLAUSE)
        clause_ms.append((time.perf_counter() - t) * 1000)
        if audio.size == 0:
            print("backend returned no audio for the first clause", file=sys.stderr)
            return 4
        t = time.perf_counter()
        audio, sr = synth.synthesize(args.paragraph or PARAGRAPH)
        paragraph_ms.append((time.perf_counter() - t) * 1000)
        paragraph_audio_s = audio.size / max(1, sr)

    clause_p50, clause_p95 = pct(clause_ms, 0.5), pct(clause_ms, 0.95)
    rtf_p50 = pct(paragraph_ms, 0.5) / max(1.0, paragraph_audio_s * 1000)
    rtf_p95 = pct(paragraph_ms, 0.95) / max(1.0, paragraph_audio_s * 1000)

    result = {
        "backend": tts.backend,
        "runs": args.runs,
        "load_ms": round(load_ms, 1),
        "first_clause_ms": [round(v, 1) for v in clause_ms],
        "first_clause_p50_ms": round(clause_p50, 1),
        "first_clause_p95_ms": round(clause_p95, 1),
        "paragraph_p50_ms": round(pct(paragraph_ms, 0.5), 1),
        "paragraph_p95_ms": round(pct(paragraph_ms, 0.95), 1),
        "paragraph_audio_s": round(paragraph_audio_s, 2),
        "rtf_p50": round(rtf_p50, 3),
        "rtf_p95": round(rtf_p95, 3),
        "rtf_budget": args.rtf_budget,
        "first_clause_budget_ms": args.first_clause_budget_ms,
    }

    print(f"backend            {tts.backend}")
    print(f"load               {load_ms:7.0f} ms")
    print(f"first clause p50   {clause_p50:7.0f} ms   p95 {clause_p95:7.0f} ms")
    print(
        f"paragraph p50      {result['paragraph_p50_ms']:7.0f} ms   "
        f"p95 {result['paragraph_p95_ms']:7.0f} ms"
    )
    print(f"paragraph audio    {paragraph_audio_s:7.2f} s")
    print(f"RTF p50 / p95      {rtf_p50:7.3f} / {rtf_p95:.3f}  (budget {args.rtf_budget})")
    if args.json:
        path = Path(args.json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(f"json               {path}")

    if rtf_p95 > args.rtf_budget:
        print(
            f"FAIL: p95 RTF {rtf_p95:.2f} exceeds {args.rtf_budget} "
            "(synthesis cannot keep up with speech)",
            file=sys.stderr,
        )
        return 3
    if clause_p95 > args.first_clause_budget_ms:
        print(
            f"FAIL: first-clause p95 {clause_p95:.0f} ms exceeds "
            f"{args.first_clause_budget_ms:.0f} ms",
            file=sys.stderr,
        )
        return 5
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
