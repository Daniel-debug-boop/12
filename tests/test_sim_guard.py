"""Offline tests for the stress harness's memory tiers, admission and guard.

The guard used to poll every 100 ms and trip only at the ceiling, so a model
allocation already inside onnxruntime pushed peak RSS ~400 MB past the target.
These tests pin the replacement: tiered ceilings, an admission decision made
before a stream loads, and a margin the watchdog trips on.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _harness():
    spec = importlib.util.spec_from_file_location(
        "stress_simulated_mic_under_test", ROOT / "scripts" / "stress_simulated_mic.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


h = _harness()


def test_four_gigabyte_machine_gets_a_strict_ceiling_with_room_for_the_host():
    limit = h.auto_ram_limit_mb(4096)
    assert limit == 2662  # 65%, so 1.4 GB stays with the OS and the call app
    assert limit < 4096 - 1024


def test_eight_and_sixteen_gigabyte_machines_scale_their_ceiling():
    assert h.auto_ram_limit_mb(8192) == 6144
    assert h.auto_ram_limit_mb(16384) == 13107
    assert h.auto_ram_limit_mb(32768) == 27852
    # Monotonic: more RAM must never mean a lower ceiling.
    limits = [h.auto_ram_limit_mb(mb) for mb in (2048, 4096, 8192, 16384, 32768)]
    assert limits == sorted(limits)


def test_unknown_or_tiny_host_still_gets_a_usable_ceiling():
    assert h.auto_ram_limit_mb(0) == 512
    assert h.auto_ram_limit_mb(1024) == 256


def test_stream_limit_matches_the_measured_tiers():
    # Measured: 2 mics on 2 vCPU / 4 GB doubled STT latency and reached 1.4 GB.
    assert h.stream_limit(2, 4096) == 1
    assert h.stream_limit(4, 8192) == 2
    assert h.stream_limit(8, 16384) == 4
    assert h.stream_limit(16, 65536) == 8


def test_admission_refuses_a_stream_that_would_cross_the_ceiling():
    # One live pipeline measured 890 MB; a second model set is ~650 MB.
    assert h.admits_stream(200, 650, 2662) is True
    assert h.admits_stream(890, 650, 1200) is False
    assert h.admits_stream(890, 650, 2662) is True
    assert h.admits_stream(2012, 650, 2662) is True  # exactly at the ceiling
    assert h.admits_stream(2013, 650, 2662) is False


def test_guard_margin_scales_with_the_ceiling_and_has_a_floor():
    assert h.guard_margin_mb(1200) == 128
    assert h.guard_margin_mb(2662) == 266
    assert h.guard_margin_mb(6144) == 614


def test_guard_trips_on_the_trigger_not_the_ceiling():
    guard = h.ResourceGuard(ram_limit_mb=1200, cpu_limit_cores=2.0)
    assert guard.margin_mb == 128
    assert guard.ram_limit_mb - guard.margin_mb == 1072
    assert guard.as_dict()["trigger_mb"] == 1072
    assert guard.as_dict()["peak_rss_mb"] == 0.0
    # A 25 ms sample interval is four times denser than the old 100 ms one.
    assert guard.interval_s <= 0.03
