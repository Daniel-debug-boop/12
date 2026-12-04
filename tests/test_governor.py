"""Quality governor: promote only on sustained load, restore when it clears."""

from __future__ import annotations

from aivoice.config import GovernorConfig
from aivoice.governor import QualityGovernor


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def _governor() -> tuple[QualityGovernor, _Clock, list[int]]:
    applied: list[int] = []
    clock = _Clock()
    gov = QualityGovernor(
        GovernorConfig(
            cpu_high_pct=80.0,
            cpu_low_pct=55.0,
            latency_high_ms=4000.0,
            latency_low_ms=2500.0,
            promote_after_s=2.0,
            demote_after_s=6.0,
        ),
        apply=applied.append,
        clock=clock,
    )
    return gov, clock, applied


def test_short_spike_does_not_change_the_level() -> None:
    gov, clock, applied = _governor()
    gov.observe(cpu_percent=100.0, latency_ms=100.0)
    clock.now = 1.0
    gov.observe(cpu_percent=100.0, latency_ms=100.0)
    clock.now = 1.9
    assert gov.observe(cpu_percent=100.0, latency_ms=100.0) == 0
    assert applied == []


def test_sustained_high_latency_engages_no_llm_then_lean() -> None:
    gov, clock, applied = _governor()
    gov.observe(cpu_percent=40.0, latency_ms=6000.0)
    clock.now = 2.0
    assert gov.observe(cpu_percent=40.0, latency_ms=6000.0) == 1
    assert gov.llm_disabled is True
    assert gov.lean_stt is False
    clock.now = 4.0
    gov.observe(cpu_percent=40.0, latency_ms=6000.0)  # start the level-2 window
    clock.now = 5.0
    assert gov.observe(cpu_percent=40.0, latency_ms=6000.0) == 1
    clock.now = 6.1
    assert gov.observe(cpu_percent=40.0, latency_ms=6000.0) == 2
    assert gov.skip_denoise is True
    assert applied == [1, 2]


def test_restore_needs_the_low_threshold_sustained() -> None:
    gov, clock, applied = _governor()
    gov.observe(cpu_percent=95.0, latency_ms=6000.0)
    clock.now = 2.0
    gov.observe(cpu_percent=95.0, latency_ms=6000.0)
    assert gov.level == 1
    # Load clears, but only for 5 s: the demote window is 6 s.
    gov.observe(cpu_percent=20.0, latency_ms=1200.0)
    clock.now = 7.0
    assert gov.observe(cpu_percent=20.0, latency_ms=1200.0) == 1
    clock.now = 8.0
    assert gov.observe(cpu_percent=20.0, latency_ms=1200.0) == 0
    assert applied == [1, 0]


def test_release_restores_full_quality_and_disabled_is_a_no_op() -> None:
    gov, clock, applied = _governor()
    gov.observe(cpu_percent=95.0, latency_ms=6000.0)
    clock.now = 2.0
    gov.observe(cpu_percent=95.0, latency_ms=6000.0)
    gov.release()
    assert gov.level == 0
    assert applied == [1, 0]

    off = QualityGovernor(GovernorConfig(enabled=False), apply=applied.append)
    assert off.observe(cpu_percent=100.0, latency_ms=9000.0) == 0
