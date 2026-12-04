"""Adaptive quality governor: give back optional work when the CPU is short.

Baseline measured on this machine (10 turns, CPU int8, no load): first audio
p50 1326 ms / p95 1534 ms, CPU mean 63 % of the machine, first-audio drift
+10.7 ms/turn. With three busy threads: first audio p50 5872 / p95 9017 /
max 10330 ms and a +405 ms/turn drift — words arrive later every turn.

The governor only ever lowers *optional* quality, never speech itself:

1. **no LLM** — fast-skip/transcript instead of a rewrite (the words still
   come out, just uncorrected);
2. **lean STT** — beam 1 instead of beam 2 (the same model, less search);
3. **no denoise** — frames go to STT untouched (can cost accuracy on noise,
   so it is the last step).

It goes back in the same order. Levels are changed only when a condition has
been sustained (``promote_after_s`` / ``demote_after_s``) so a one-second
spike does not flap the pipeline. Aggressive model switching is deliberately
not here: swapping STT weights would throw away the warm model that the
baseline shows is the expensive part.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from collections.abc import Callable

from .config import GovernorConfig

log = logging.getLogger(__name__)

LEVELS = ("full", "no_llm", "lean")


class QualityGovernor:
    """Hysteresis around three levels; ``apply`` runs on every change."""

    def __init__(
        self,
        cfg: GovernorConfig,
        *,
        apply: Callable[[int], None] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.cfg = cfg
        self._apply = apply
        self._clock = clock
        self.level = 0
        self._pending = 0
        self._pending_since = clock()
        self._lock = threading.Lock()
        self._cpu = CpuMeter()
        self._last_cpu: float | None = None
        self._last_latency: float | None = None

    @property
    def name(self) -> str:
        return LEVELS[self.level]

    @property
    def llm_disabled(self) -> bool:
        return self.level >= 1

    @property
    def lean_stt(self) -> bool:
        return self.level >= 2

    @property
    def skip_denoise(self) -> bool:
        return self.level >= 2

    def observe(
        self, *, cpu_percent: float | None = None, latency_ms: float | None = None
    ) -> int:
        """Sample once; returns the level after any sustained change."""
        if not self.cfg.enabled:
            return self.level
        if cpu_percent is None:
            cpu_percent = self._cpu.percent()
        with self._lock:
            if cpu_percent is not None:
                self._last_cpu = cpu_percent
            if latency_ms is not None:
                self._last_latency = latency_ms
            high = self._is_high()
            low = self._is_low()
            now = self._clock()
            want = self.level
            if high and self.level < len(LEVELS) - 1:
                want = self.level + 1
            elif low and self.level > 0:
                want = self.level - 1
            if want == self.level:
                self._pending = self.level
                return self.level
            if want != self._pending:
                self._pending = want
                self._pending_since = now
                return self.level
            wait = self.cfg.promote_after_s if want > self.level else self.cfg.demote_after_s
            if now - self._pending_since < wait:
                return self.level
            self.level = want
        log.warning(
            "quality governor -> %s (cpu %.1f%% of machine, last first-audio %s ms)",
            self.name,
            self._machine_cpu(),
            None if self._last_latency is None else round(self._last_latency, 0),
        )
        if self._apply is not None:
            try:
                self._apply(self.level)
            except Exception:
                log.exception("quality governor apply(%d) failed", self.level)
        return self.level

    def release(self) -> None:
        """Called on shutdown; restores the full-quality level."""
        if self.level:
            self.level = 0
            if self._apply is not None:
                self._apply(0)

    def _is_high(self) -> bool:
        if self._machine_cpu() >= self.cfg.cpu_high_pct:
            return True
        return (
            self._last_latency is not None
            and self._last_latency >= self.cfg.latency_high_ms
        )

    def _is_low(self) -> bool:
        cpu = self._machine_cpu()
        return (
            cpu <= self.cfg.cpu_low_pct
            and (self._last_latency is None or self._last_latency <= self.cfg.latency_low_ms)
        )

    def _machine_cpu(self) -> float:
        if self._last_cpu is None:
            return 0.0
        cpus = max(1, os.cpu_count() or 1)
        return self._last_cpu / cpus


class CpuMeter:
    """This process's CPU in the psutil convention: 100 == one full core.

    ``os.times()`` is standard library and exists on POSIX and Windows, so the
    governor needs no psutil (which is only a development dependency for the
    benchmark's sampling). A value above 100 % is a multi-threaded process.
    """

    def __init__(self) -> None:
        self._last = self._read()
        self._last_at = time.monotonic()

    @staticmethod
    def _read() -> float:
        t = os.times()
        return t.user + t.system + t.children_user + t.children_system

    def percent(self) -> float | None:
        now = time.monotonic()
        busy = self._read()
        dt = now - self._last_at
        if dt <= 0.0:
            return None
        core_percent = (busy - self._last) / dt * 100.0
        self._last = busy
        self._last_at = now
        return max(0.0, core_percent)
