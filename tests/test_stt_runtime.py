from __future__ import annotations

import sys
import types

import numpy as np

from aivoice.config import SttConfig
from aivoice.stages import stt as stt_mod
from aivoice.stages.stt import Transcriber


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


def test_cuda_error_match_needs_a_cuda_token_and_a_load_failure():
    assert stt_mod._is_cuda_runtime_error(
        RuntimeError("Library libcublas.so.12 is not found or cannot be loaded")
    )
    assert stt_mod._is_cuda_runtime_error(RuntimeError("CUDA driver version is insufficient"))
    # Non-CUDA failures must never be turned into a quiet CPU fallback.
    assert not stt_mod._is_cuda_runtime_error(RuntimeError("audio buffer cannot be loaded"))
    assert not stt_mod._is_cuda_runtime_error(RuntimeError("no such file: model.bin"))
    assert not stt_mod._is_cuda_runtime_error(ValueError("bad temperature schedule"))


class _Info:
    language = "en"
    language_probability = 0.9


class _FakeWhisperModel:
    """Builds on any device; CUDA decoding fails like a venv without libcublas."""

    def __init__(self, path, device="cpu", compute_type="int8", cpu_threads=1, num_workers=1):
        self.device = device
        self.compute_type = compute_type

    def transcribe(self, audio, **kwargs):
        if self.device == "cuda":
            raise RuntimeError("Library libcublas.so.12 is not found or cannot be loaded")
        return [], _Info()


def _fake_stage(monkeypatch) -> None:
    monkeypatch.setitem(
        sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=_FakeWhisperModel)
    )
    monkeypatch.setattr(Transcriber, "_resolve_model", lambda self: "fake-model")
    monkeypatch.setattr(stt_mod, "ensure_cuda_libraries", list)
    monkeypatch.setattr(stt_mod, "_cuda_devices", lambda: 1)


def test_load_falls_back_to_cpu_when_the_cuda_runtime_will_not_load(monkeypatch):
    _fake_stage(monkeypatch)

    class _CudaBuildFails(_FakeWhisperModel):
        def __init__(self, path, device="cpu", compute_type="int8", cpu_threads=1, num_workers=1):
            if device == "cuda":
                raise RuntimeError("Library libcublas.so.12 is not found or cannot be loaded")
            super().__init__(path, device, compute_type, cpu_threads, num_workers)

    monkeypatch.setitem(
        sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=_CudaBuildFails)
    )
    transcriber = Transcriber(SttConfig(device="auto", compute_type="auto"))
    transcriber.load()
    assert (transcriber._device, transcriber._compute_type) == ("cpu", "int8")
    assert transcriber._force_cpu is True


def test_decode_falls_back_to_cpu_after_a_cuda_load_failure(monkeypatch):
    _fake_stage(monkeypatch)
    transcriber = Transcriber(SttConfig(device="auto", compute_type="auto", normalize_audio=False))
    transcriber.load()
    # ctranslate2 loads its CUDA libraries lazily, so building succeeds on CUDA.
    assert transcriber._device == "cuda"
    result = transcriber.transcribe(np.zeros(1600, dtype=np.float32))
    assert result.text == ""
    assert (transcriber._device, transcriber._compute_type) == ("cpu", "int8")


def test_unrelated_decode_failures_are_not_masked_by_the_fallback(monkeypatch):
    class _Broken(_FakeWhisperModel):
        def transcribe(self, audio, **kwargs):
            raise RuntimeError("audio buffer is empty")

    _fake_stage(monkeypatch)
    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=_Broken))
    transcriber = Transcriber(SttConfig(device="auto", compute_type="auto", normalize_audio=False))
    transcriber.load()
    try:
        transcriber.transcribe(np.zeros(1600, dtype=np.float32))
    except stt_mod.StageError as exc:
        assert "audio buffer is empty" in str(exc)
    else:  # pragma: no cover - the failure must surface
        raise AssertionError("a non-CUDA decode error must not be swallowed")
    assert transcriber._device == "cuda"
