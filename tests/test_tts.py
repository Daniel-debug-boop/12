from __future__ import annotations

import numpy as np

from aivoice.config import TtsConfig
from aivoice.stages.tts import Synthesizer


def test_expressive_route_requires_configured_command_and_cpu_headroom(monkeypatch):
    synthesizer = Synthesizer(TtsConfig(expressive_command=["openvoice", "--text", "{text}"]))
    monkeypatch.setattr("aivoice.stages.tts.available_cpu_count", lambda: 2)

    assert not synthesizer._use_expressive_backend("That is wonderful!", "balanced")

    monkeypatch.setattr("aivoice.stages.tts.available_cpu_count", lambda: 4)
    assert synthesizer._use_expressive_backend("That is wonderful!", "balanced")
    assert not synthesizer._use_expressive_backend("A short question?", "balanced")


def test_expressive_route_invokes_command_when_eligible(monkeypatch):
    synthesizer = Synthesizer(TtsConfig(expressive_command=["openvoice", "--text", "{text}"]))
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
    synthesizer = Synthesizer(TtsConfig(expressive_command=["openvoice", "--text", "{text}"]))
    monkeypatch.setattr("aivoice.stages.tts.available_cpu_count", lambda: 8)

    assert not synthesizer._use_expressive_backend("That is wonderful!", "discord")
    assert not synthesizer._use_expressive_backend("A long " * 20, "game")
