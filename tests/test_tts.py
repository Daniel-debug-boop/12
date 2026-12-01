from __future__ import annotations

import sys

import numpy as np
import pytest

from aivoice.config import TtsConfig
from aivoice.errors import ModelMissingError
from aivoice.stages.tts import Synthesizer


def test_expressive_route_requires_configured_command_and_cpu_headroom(monkeypatch):
    synthesizer = Synthesizer(TtsConfig(backend="piper", expressive_command=["openvoice", "--text", "{text}"]))
    monkeypatch.setattr("aivoice.stages.tts.available_cpu_count", lambda: 2)

    assert not synthesizer._use_expressive_backend("That is wonderful!", "balanced")

    monkeypatch.setattr("aivoice.stages.tts.available_cpu_count", lambda: 4)
    assert synthesizer._use_expressive_backend("That is wonderful!", "balanced")
    assert not synthesizer._use_expressive_backend("A short question?", "balanced")


def test_persistent_worker_is_preloaded_only_for_eligible_profiles(monkeypatch):
    synthesizer = Synthesizer(
        TtsConfig(expressive_worker_command=["python", "worker.py"])
    )
    monkeypatch.setattr("aivoice.stages.tts.available_cpu_count", lambda: 4)
    calls = []
    monkeypatch.setattr(synthesizer, "load", lambda: calls.append("load"))
    monkeypatch.setattr(
        synthesizer, "_ensure_expressive_worker", lambda: calls.append("worker")
    )
    monkeypatch.setattr(
        synthesizer, "synthesize", lambda *args, **kwargs: (np.ones(1), 22050)
    )

    synthesizer.warmup(profile="fast_call")
    assert calls == ["load"]

    calls.clear()
    synthesizer.warmup(profile="balanced")
    assert calls == ["load", "worker"]


def test_expressive_route_invokes_command_when_eligible(monkeypatch):
    synthesizer = Synthesizer(TtsConfig(backend="piper", expressive_command=["openvoice", "--text", "{text}"]))
    monkeypatch.setattr("aivoice.stages.tts.available_cpu_count", lambda: 4)
    calls = []

    def command(text, *, command=None):
        calls.append((text, command))
        return np.ones(1, dtype=np.float32), 24000

    def piper(*args, **kwargs):
        raise AssertionError("Piper should not be called for an eligible expressive clause")

    monkeypatch.setattr(synthesizer, "_command", command)
    monkeypatch.setattr(synthesizer, "_piper_synthesize", piper)

    audio, sample_rate = synthesizer.synthesize("That is wonderful!", profile="balanced")

    assert audio.size == 1
    assert sample_rate == 24000
    assert calls == [("That is wonderful!", ["openvoice", "--text", "{text}"])]


def test_low_latency_profiles_always_keep_piper(monkeypatch):
    synthesizer = Synthesizer(TtsConfig(backend="piper", expressive_command=["openvoice", "--text", "{text}"]))
    monkeypatch.setattr("aivoice.stages.tts.available_cpu_count", lambda: 8)

    assert not synthesizer._use_expressive_backend("That is wonderful!", "discord")
    assert not synthesizer._use_expressive_backend("A long " * 20, "game")


def test_persistent_worker_can_be_selected_for_expressive_text(monkeypatch):
    synthesizer = Synthesizer(
        TtsConfig(expressive_worker_command=["python", "worker.py"])
    )
    monkeypatch.setattr("aivoice.stages.tts.available_cpu_count", lambda: 4)

    assert synthesizer._use_expressive_backend("That is wonderful!", "balanced")


def test_persistent_worker_is_started_once(monkeypatch):
    synthesizer = Synthesizer(
        TtsConfig(expressive_worker_command=["{python}", "worker.py", "--serve"])
    )
    starts = []

    class FakeWorker:
        stdin = None
        stdout = None

        @staticmethod
        def poll():
            return None

        @staticmethod
        def wait(timeout=None):
            return 0

    monkeypatch.setattr(
        "aivoice.stages.tts.subprocess.Popen",
        lambda argv, **kwargs: starts.append((argv, kwargs)) or FakeWorker(),
    )
    monkeypatch.setattr(synthesizer, "_read_expressive_worker_line", lambda: {"ready": True})

    synthesizer._ensure_expressive_worker()
    synthesizer._ensure_expressive_worker()

    assert len(starts) == 1
    assert starts[0][0][0] == sys.executable
    synthesizer.close()


def test_missing_piper_does_not_implicitly_load_kokoro(tmp_path, monkeypatch):
    synthesizer = Synthesizer(
        TtsConfig(
            backend="piper",
            piper_model_path="missing.onnx",
            piper_config_path="missing.onnx.json",
            model_path="kokoro.onnx",
            voices_path="voices.bin",
        )
    )
    (tmp_path / "kokoro.onnx").touch()
    (tmp_path / "voices.bin").touch()
    monkeypatch.setattr(synthesizer, "_path", lambda path: tmp_path / path)

    def fail_if_kokoro_loads(*args):
        raise AssertionError("Kokoro fallback was called")

    monkeypatch.setattr(synthesizer, "_load_kokoro", fail_if_kokoro_loads)

    with pytest.raises(ModelMissingError, match="TTS files missing"):
        synthesizer.load()

    assert synthesizer.backend == "piper"
