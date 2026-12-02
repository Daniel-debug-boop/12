from __future__ import annotations

from aivoice.stages import stt as stt_mod


def test_auto_selects_cuda_float16_when_ctranslate2_sees_a_device(monkeypatch):
    monkeypatch.setattr(stt_mod, "_cuda_devices", lambda: 1)
    assert stt_mod.resolve_runtime("auto", "auto") == ("cuda", "float16")


def test_auto_falls_back_to_cpu_int8_without_a_device(monkeypatch):
    monkeypatch.setattr(stt_mod, "_cuda_devices", lambda: 0)
    assert stt_mod.resolve_runtime("auto", "auto") == ("cpu", "int8")


def test_explicit_device_and_compute_type_always_win(monkeypatch):
    monkeypatch.setattr(stt_mod, "_cuda_devices", lambda: 1)
    assert stt_mod.resolve_runtime("cpu", "int8") == ("cpu", "int8")
    assert stt_mod.resolve_runtime("cuda", "int8_float16") == ("cuda", "int8_float16")
