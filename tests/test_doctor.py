from __future__ import annotations

import json
from types import SimpleNamespace

from aivoice import cli
from aivoice.cli import _checked_python_packages, _required_model_groups, _routing_checks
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


def test_doctor_model_checks_follow_the_selected_tts_backend():
    cfg = Config()
    assert "tts" in _required_model_groups(cfg)
    assert "kokoro" not in _required_model_groups(cfg)

    cfg.tts.backend = "kokoro"
    groups = _required_model_groups(cfg)
    assert "kokoro" in groups
    assert "tts" not in groups


def test_passthrough_doctor_does_not_require_model_assets():
    cfg = Config()
    cfg.runtime.mode = "passthrough"

    assert _required_model_groups(cfg) == set()


def test_doctor_checks_only_the_selected_optional_tts_and_stt_packages():
    cfg = Config()
    cfg.runtime.mode = "passthrough"

    packages = _checked_python_packages(cfg)

    assert "faster-whisper" not in packages
    assert "piper-tts" not in packages
    assert "kokoro-onnx" not in packages


def test_doctor_explains_how_to_fix_a_missing_configured_input():
    cfg = Config()
    cfg.audio.input_device = "missing microphone"

    checks = _checks(cfg, sinks=[], sources=[], default_sink=None)

    input_check = next(row for row in checks if row[1] == "configured microphone")
    assert input_check[0] == "warn"
    assert "aivoice devices" in input_check[2]


def test_doctor_warns_that_the_virtual_mic_is_linux_only(monkeypatch):
    monkeypatch.setattr(cli.platform, "system", lambda: "Darwin")

    status, label, detail = cli._platform_check()

    assert (status, label) == ("warn", "platform")
    assert "Linux-only" in detail
    assert "Darwin" in detail


def test_doctor_accepts_linux_without_a_warning(monkeypatch):
    monkeypatch.setattr(cli.platform, "system", lambda: "Linux")

    status, label, _ = cli._platform_check()

    assert (status, label) == ("ok", "platform")


def _force_backends(monkeypatch, *, cuda: bool, suggestion: str) -> None:
    """Pin the detected backend: it is a property of the test machine.

    Without this, the same assertion passes on a CPU-only box and fails on a GPU
    one, which is exactly the kind of test that breaks CI.
    """
    import aivoice.config as config_mod

    monkeypatch.setattr(
        config_mod,
        "_probe_gpu_backends",
        lambda **_: {"cuda": cuda, "rocm": False, "vulkan": False, "metal": False, "oci": False},
    )
    monkeypatch.setattr(config_mod, "suggest_llm_backend", lambda **_: suggestion)


def test_doctor_json_output_is_valid_json(monkeypatch, capsys):
    monkeypatch.setattr(cli, "_cfg", lambda args: Config())
    monkeypatch.setattr(cli, "_doctor_checks", lambda cfg: [("warn", "sample", "detail")])
    _force_backends(monkeypatch, cuda=False, suggestion="cpu")

    assert cli.cmd_doctor(SimpleNamespace(json=True)) == 0
    result = json.loads(capsys.readouterr().out)

    assert result == [{"status": "warn", "check": "sample", "detail": "detail"}, {"status": "ok", "check": "LLM backend", "detail": "detected: CPU"}]


def test_doctor_reports_the_detected_gpu_backend(monkeypatch, capsys):
    monkeypatch.setattr(cli, "_cfg", lambda args: Config())
    monkeypatch.setattr(cli, "_doctor_checks", lambda cfg: [])
    _force_backends(monkeypatch, cuda=True, suggestion="cuda")

    assert cli.cmd_doctor(SimpleNamespace(json=True)) == 0
    result = json.loads(capsys.readouterr().out)

    assert result == [{"status": "ok", "check": "LLM backend", "detail": "detected: CUDA"}]
