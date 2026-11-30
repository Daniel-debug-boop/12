"""Stage timing and percentile reporting.

The number that actually matters for a live conversation is
`e2e_first_audio_ms`: from the moment the user stops talking to the moment the
first synthesized sample leaves the sound card. Everything else is diagnosis.
"""

from __future__ import annotations

import json
import logging
import math
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

log = logging.getLogger(__name__)


def _percentile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    idx = (len(sorted_vals) - 1) * q
    lo, hi = math.floor(idx), math.ceil(idx)
    if lo == hi:
        return sorted_vals[lo]
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (idx - lo)


@dataclass
class Stats:
    count: int
    mean_ms: float
    p50_ms: float
    p90_ms: float
    p95_ms: float
    max_ms: float
    min_ms: float
    p99_ms: float = 0.0

    def as_row(self) -> str:
        return (
            f"{self.count:>5}  {self.p50_ms:>8.1f}  {self.p90_ms:>8.1f}  "
            f"{self.p95_ms:>8.1f}  {self.p99_ms:>8.1f}  {self.mean_ms:>8.1f}  {self.max_ms:>8.1f}"
        )


class Metrics:
    """Thread-safe in-memory reservoir + optional JSONL sink."""

    def __init__(self, jsonl_path: str | Path | None = None, cap: int = 20_000) -> None:
        self._samples: dict[str, list[float]] = {}
        self._counters: dict[str, int] = {}
        self._lock = threading.Lock()
        self._cap = cap
        self.jsonl_path = Path(jsonl_path) if jsonl_path else None
        if self.jsonl_path:
            self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)

    # -- recording ----------------------------------------------------- #
    def record(self, name: str, ms: float, **tags) -> None:
        with self._lock:
            bucket = self._samples.setdefault(name, [])
            bucket.append(float(ms))
            if len(bucket) > self._cap:
                del bucket[: len(bucket) - self._cap]
        if self.jsonl_path:
            self._append_jsonl({"ts": time.time(), "stage": name, "ms": round(ms, 3), **tags})

    def counter(self, name: str, n: int = 1) -> None:
        """Increment an event counter (fast-skips, drops, barge-ins)."""
        with self._lock:
            self._counters[name] = self._counters.get(name, 0) + n

    def counters(self) -> dict[str, int]:
        with self._lock:
            return dict(self._counters)

    @contextmanager
    def timer(self, name: str, **tags) -> Iterator[None]:
        t0 = time.perf_counter_ns()
        try:
            yield
        finally:
            self.record(name, (time.perf_counter_ns() - t0) / 1e6, **tags)

    def time_call(self, name: str, fn, *args, **kwargs):
        t0 = time.perf_counter_ns()
        out = fn(*args, **kwargs)
        self.record(name, (time.perf_counter_ns() - t0) / 1e6)
        return out

    # -- reporting ----------------------------------------------------- #
    def names(self) -> list[str]:
        with self._lock:
            return list(self._samples)

    def stats(self, name: str) -> Stats:
        with self._lock:
            vals = sorted(self._samples.get(name, []))
        if not vals:
            return Stats(0, 0, 0, 0, 0, 0, 0)
        return Stats(
            count=len(vals),
            mean_ms=sum(vals) / len(vals),
            p50_ms=_percentile(vals, 0.50),
            p90_ms=_percentile(vals, 0.90),
            p95_ms=_percentile(vals, 0.95),
            max_ms=vals[-1],
            min_ms=vals[0],
            p99_ms=_percentile(vals, 0.99),
        )

    def summary(self) -> dict[str, Stats]:
        return {name: self.stats(name) for name in self.names()}

    def table(self, title: str = "stage timings (ms)") -> str:
        rows = [
            f"{title}",
            (
                f"{'stage':<28}{'n':>5}  {'p50':>8}  {'p90':>8}  {'p95':>8}  "
                f"{'p99':>8}  {'mean':>8}  {'max':>8}"
            ),
        ]
        for name, st in sorted(self.summary().items()):
            rows.append(f"{name:<28}{st.as_row()}")
        counters = self.counters()
        if counters:
            rows.append("counters: " + ", ".join(f"{k}={v}" for k, v in sorted(counters.items())))
        return "\n".join(rows)

    def reset(self) -> None:
        with self._lock:
            self._samples.clear()
            self._counters.clear()

    def _append_jsonl(self, record: dict) -> None:
        try:
            assert self.jsonl_path is not None
            with self.jsonl_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError as exc:  # never let telemetry break audio
            log.debug("metrics jsonl write failed: %s", exc)


class Stopwatch:
    """Nanosecond stopwatch with named laps, used by bench and the pipeline."""

    __slots__ = ("_laps", "_t0")

    def __init__(self) -> None:
        self._t0 = time.perf_counter_ns()
        self._laps: dict[str, float] = {}

    def lap(self, name: str) -> float:
        now = time.perf_counter_ns()
        ms = (now - self._t0) / 1e6
        self._laps[name] = ms
        self._t0 = now
        return ms

    @property
    def laps(self) -> dict[str, float]:
        return dict(self._laps)

    def total_ms(self) -> float:
        return sum(self._laps.values())


def benchmark(fn, warmup: int = 1, repeat: int = 5) -> Stats:
    """Run `fn` and return latency stats. Used by `aivoice bench`."""
    for _ in range(max(0, warmup)):
        fn()
    m = Metrics()
    for _ in range(max(1, repeat)):
        with m.timer("x"):
            fn()
    return m.stats("x")


def format_stats_row(name: str, st: Stats, width: int = 28) -> str:
    return f"{name:<{width}}{st.as_row()}"


__all__ = ["Metrics", "Stats", "Stopwatch", "asdict", "benchmark", "format_stats_row"]
