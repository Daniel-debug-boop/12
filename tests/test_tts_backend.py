from __future__ import annotations

import shutil
from pathlib import Path

from aivoice.config import TtsConfig
from aivoice.stages.tts import Synthesizer, available_cpu_count


def test_cpu_count_is_positive() -> None:
    assert available_cpu_count() >= 1


def test_none_backend_is_unavailable() -> None:
    assert Synthesizer(TtsConfig(backend="none")).available is False


def test_command_backend_needs_a_command() -> None:
    assert Synthesizer(TtsConfig(backend="command")).available is False
    assert Synthesizer(TtsConfig(backend="command", command=["true"])).available is True


def test_espeak_availability_tracks_the_binary() -> None:
    expected = shutil.which("espeak-ng") is not None
    assert Synthesizer(TtsConfig(backend="espeak")).available is expected


def test_piper_backend_needs_both_model_files(tmp_path: Path) -> None:
    cfg = TtsConfig(
        backend="piper",
        piper_model_path=str(tmp_path / "voice.onnx"),
        piper_config_path=str(tmp_path / "voice.onnx.json"),
    )
    synth = Synthesizer(cfg)
    assert synth.available is False

    (tmp_path / "voice.onnx").write_bytes(b"onnx")
    assert synth.available is False

    (tmp_path / "voice.onnx.json").write_text("{}", encoding="utf-8")
    assert synth.available is True


def test_kokoro_backend_needs_both_files(tmp_path: Path) -> None:
    cfg = TtsConfig(
        backend="kokoro",
        model_path=str(tmp_path / "k.onnx"),
        voices_path=str(tmp_path / "v.bin"),
    )
    synth = Synthesizer(cfg)
    assert synth.available is False
    (tmp_path / "k.onnx").write_bytes(b"x")
    (tmp_path / "v.bin").write_bytes(b"y")
    assert synth.available is True


def test_default_voice_is_the_cc0_one() -> None:
    cfg = TtsConfig()
    assert "en_US-joe-medium" in cfg.piper_model_path
    assert "lessac" not in cfg.piper_model_path
