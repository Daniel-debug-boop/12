from __future__ import annotations

from aivoice.cli import _routing_checks
from aivoice.config import Config


def _checks(cfg, *, sinks, sources, default_sink):
    return _routing_checks(
        cfg,
        sinks=sinks,
        sources=sources,
        input_devices=[],
        output_devices=sinks,
        default_sink=default_sink,
        default_input=None,
    )


def test_doctor_warns_when_inbound_monitor_and_output_share_sink():
    cfg = Config()
    cfg.inbound.enabled = True

    checks = _checks(
        cfg,
        sinks=["desktop-speakers"],
        sources=["desktop-speakers.monitor"],
        default_sink="desktop-speakers",
    )

    loop_check = next(row for row in checks if row[1] == "inbound feedback loop")
    assert loop_check[0] == "warn"


def test_doctor_accepts_separate_headphone_output_sink():
    cfg = Config()
    cfg.inbound.enabled = True
    cfg.inbound.output_device = "headphones"

    checks = _checks(
        cfg,
        sinks=["desktop-speakers", "headphones"],
        sources=["desktop-speakers.monitor"],
        default_sink="desktop-speakers",
    )

    loop_check = next(row for row in checks if row[1] == "inbound feedback loop")
    assert loop_check[0] == "ok"


def test_doctor_warns_when_assistant_uses_its_own_virtual_mic():
    cfg = Config()
    cfg.audio.input_device = "AI_Clean_Mic"

    checks = _checks(
        cfg,
        sinks=[],
        sources=[],
        default_sink=None,
    )

    input_check = next(row for row in checks if row[1] == "assistant input routing")
    assert input_check[0] == "warn"
