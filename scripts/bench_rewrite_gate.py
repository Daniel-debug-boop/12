#!/usr/bin/env python3
"""A/B the rewrite gate: speak as soon as coverage is proven, or at the end.

Runs the real `Pipeline._process_text` path with the configured LLM and prints
time-to-first-audio. "Ungated" forces the previous behaviour (decide only after
the last token) by patching the gate shut.

Each mode runs in its own process: KV/prompt caches and allocator state from one
mode must not warm the next one, or the second mode looks faster than it is.

    python scripts/bench_rewrite_gate.py            # both, isolated, 3 turns each
    python scripts/bench_rewrite_gate.py --reps 3   # repeat the pair 3 times

See docs/REWRITE_FIDELITY.md for the guarantee this measures.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from types import SimpleNamespace

SOURCE = (
    "so um basically we was going to the the shop yesterday and it cost "
    "too much money you know"
)


def run_turns(mode: str, turns: int, model_path: str | None) -> list[tuple[float, float, float]]:
    """Return (first_audio_ms, gate_wait_ms, total_ms) per turn."""
    import aivoice.pipeline as pipeline_mod
    from aivoice.config import load_config
    from aivoice.metrics import Metrics
    from aivoice.pipeline import Pipeline, TextJob
    from aivoice.stages.llm import Rewriter

    if mode == "ungated":
        pipeline_mod.partial_rewrite_is_viable = lambda source, partial: False

    cfg = load_config()
    if model_path:
        cfg.llm.model_path = model_path
    cfg.llm.fast_skip.enabled = False
    cfg.runtime.print_transcript = False

    pipe = Pipeline.__new__(Pipeline)
    pipe.cfg = cfg
    pipe.metrics = Metrics()
    pipe.rewriter = Rewriter(cfg.llm)
    pipe.glossary = SimpleNamespace(
        protect=lambda text: SimpleNamespace(text=text, mapping={}, patterns=[])
    )
    pipe._is_stale = lambda generation: False
    pipe.rewriter.load()

    first_audio: list[float] = []
    spoken: list[tuple[str, str]] = []
    out: list[tuple[float, float, float]] = []
    for turn in range(turns):
        first_audio.clear()
        spoken.clear()
        start = time.perf_counter()
        def emit(job, text, source, _start=start):
            first_audio.append((time.perf_counter() - _start) * 1000)
            spoken.append((text, source))

        pipe._emit = emit
        pipe._process_text(TextJob(1, SOURCE, 0, 0.0))
        total = (time.perf_counter() - start) * 1000
        gate_stats = pipe.metrics.summary().get("llm_gate_wait_ms")
        gate = float(gate_stats.p50_ms) if gate_stats else float("nan")
        kinds = ",".join(sorted({source for _, source in spoken}))
        first = first_audio[0] if first_audio else float("nan")
        out.append((first, gate, total))
        print(
            f"  {mode:8s} turn {turn + 1}: first audio {first:7.0f} ms  "
            f"gate {gate:6.0f} ms  total {total:7.0f} ms  sources={{{kinds}}}",
            flush=True,
        )
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--turns", type=int, default=3, help="turns per process (default 3)")
    parser.add_argument("--reps", type=int, default=1, help="repeat each side N times")
    parser.add_argument("--model", default=None, help="override llm.model_path")
    parser.add_argument("--mode", choices=["both", "gated", "ungated"], default="both")
    parser.add_argument("--_child", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args._child:
        run_turns(args.mode, args.turns, args.model)
        return 0

    if args.mode != "both":
        run_turns(args.mode, args.turns, args.model)
        return 0

    for _ in range(args.reps):
        for mode in ("ungated", "gated"):
            print(f"== {mode} (isolated process) ==", flush=True)
            cmd = [sys.executable, __file__, "--mode", mode, "--turns", str(args.turns), "--_child"]
            if args.model:
                cmd += ["--model", args.model]
            subprocess.run(cmd, check=False)

    # The numbers above are per process; summarise the warm turns from a quick
    # in-process measurement only if the caller wants a single figure.
    print(
        "\nInterpretation: gated first audio <= ungated by construction. The gate\n"
        "releases at the token where coverage passes; if that token is the last\n"
        "one, both are identical. Compare the 'gate' column against 'total' to see\n"
        "how much generation time the listener no longer waits for."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
