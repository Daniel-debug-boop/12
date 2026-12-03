"""The rescue model must be releasable, and the cache policy must hold."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import numpy as np
import pytest

from aivoice.config import SttConfig
from aivoice.stages.stt import Transcriber


class _FakeModel:
    instances: ClassVar[list[_FakeModel]] = []

    def __init__(self, path, **kwargs):
        self.path = str(path)
        self.closed = False
        self.rescue = "rescue" in self.path
        type(self).instances.append(self)

    def transcribe(self, audio, **kwargs):
        if self.rescue:
            seg = SimpleNamespace(text=" hello", avg_logprob=-2.0)
        else:
            # Empty, low-confidence first pass: this is what triggers a rescue.
            seg = SimpleNamespace(text="", avg_logprob=-5.0)
        info = SimpleNamespace(language="en", language_probability=1.0)
        return [seg], info

    def close(self):
        self.closed = True


@pytest.fixture()
def weights(tmp_path: Path, monkeypatch):
    base = tmp_path / "base"
    rescue = tmp_path / "rescue"
    for path in (base, rescue):
        path.mkdir()
        (path / "model.bin").write_bytes(b"fake")
    fresh = type("_Fresh", (_FakeModel,), {"instances": []})
    monkeypatch.setattr("faster_whisper.WhisperModel", fresh)
    return str(base), str(rescue), fresh


def test_close_releases_the_first_and_rescue_models(weights) -> None:
    base, rescue, fake = weights
    tr = Transcriber(SttConfig(model=base, rescue_model=rescue))
    tr.transcribe(np.zeros(16000, dtype=np.float32), 16000)
    assert tr._rescue_tr is not None

    tr.close()

    assert tr._model is None
    assert tr._rescue_tr is None
    assert len(fake.instances) == 2
    assert all(model.closed for model in fake.instances)


def test_cached_rescue_is_loaded_once_across_turns(weights) -> None:
    base, rescue, fake = weights
    tr = Transcriber(SttConfig(model=base, rescue_model=rescue, rescue_cache=True))
    audio = np.zeros(16000, dtype=np.float32)

    tr.transcribe(audio, 16000)
    first = tr._rescue_tr
    tr.transcribe(audio, 16000)

    assert tr._rescue_tr is first
    assert len(fake.instances) == 2  # base + rescue, not one load per turn
    tr.close()


def test_memory_conscious_policy_releases_after_the_pass(weights) -> None:
    base, rescue, fake = weights
    tr = Transcriber(SttConfig(model=base, rescue_model=rescue, rescue_cache=False))
    audio = np.zeros(16000, dtype=np.float32)

    tr.transcribe(audio, 16000)

    assert tr._rescue_tr is None
    assert len(fake.instances) == 2
    assert fake.instances[1].closed is True

    # The next uncertain turn pays the reload instead of holding the RAM.
    tr.transcribe(audio, 16000)
    assert len(fake.instances) == 3
    assert tr._rescue_tr is None
    tr.close()
