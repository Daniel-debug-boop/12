import pytest

from aivoice import audio
from aivoice.audio import windows_io as wio


def test_is_windows_returns_bool():
    assert isinstance(wio.is_windows(), bool)


def test_list_devices_does_not_require_sounddevice(monkeypatch):
    def boom():
        raise RuntimeError("sounddevice is not installed; pip install sounddevice")

    monkeypatch.setattr(wio, "_sd", boom)
    with pytest.raises(RuntimeError):
        wio.list_devices()


def test_find_vb_cable_ok(monkeypatch):
    monkeypatch.setattr(wio, "list_devices", lambda: [
        {"index": 0, "name": "CABLE Output (VB-Audio Virtual Cable)",
         "max_input": 2, "max_output": 0, "default_samplerate": 44100.0},
    ])
    found = wio.find_vb_cable()
    assert found is not None
    assert found["input"]["max_input"] > 0


def test_find_vb_cable_none(monkeypatch):
    monkeypatch.setattr(wio, "list_devices", lambda: [
        {"index": 0, "name": "Built-in Mic", "max_input": 1,
         "max_output": 0, "default_samplerate": 44100.0},
    ])
    assert wio.find_vb_cable() is None


def test_vb_cable_instructions(monkeypatch):
    monkeypatch.setattr(wio, "find_vb_cable", lambda: None)
    assert "VB-CABLE" in wio.vb_cable_instructions()
