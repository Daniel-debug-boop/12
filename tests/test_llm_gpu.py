from __future__ import annotations

import sys
import types

from aivoice import gpu_libs
from aivoice.config import LlmConfig
from aivoice.stages import llm as llm_mod
from aivoice.stages.llm import Rewriter


def _fake_engine(monkeypatch, calls: list[str]) -> None:
    """A llama.cpp stand-in that records the order of GPU setup calls."""

    class _FakeLlama:
        def __init__(self, **kwargs):
            calls.append(f"llama:{kwargs.get('n_gpu_layers')}")

    monkeypatch.setitem(sys.modules, "llama_cpp", types.SimpleNamespace(Llama=_FakeLlama))


def _model(tmp_path) -> str:
    path = tmp_path / "model.gguf"
    path.write_bytes(b"not really a gguf")
    return str(path)


def test_llm_preloads_nvidia_libraries_before_building_a_gpu_model(tmp_path, monkeypatch):
    """The CUDA wheel dlopens libcublas by soname, exactly like ctranslate2.

    Preloading has to happen *before* ``Llama(...)`` is constructed, otherwise
    the loader fails first and the GPU never gets used.
    """
    calls: list[str] = []
    _fake_engine(monkeypatch, calls)
    monkeypatch.setattr(llm_mod, "gpu_layers_for", lambda backend: 16)

    def _preload() -> list[str]:
        calls.append("preload")
        return ["/fake/nvidia/cublas/lib"]

    monkeypatch.setattr(gpu_libs, "ensure_cuda_libraries", _preload)

    rewriter = Rewriter(LlmConfig(model_path=_model(tmp_path), n_threads=1))
    rewriter.load()

    assert calls == ["preload", "llama:16"]


def test_cpu_backend_never_touches_the_cuda_libraries(tmp_path, monkeypatch):
    calls: list[str] = []
    _fake_engine(monkeypatch, calls)
    monkeypatch.setattr(llm_mod, "gpu_layers_for", lambda backend: 0)

    def _preload() -> list[str]:  # pragma: no cover - must not run
        raise AssertionError("preload must not run without GPU layers")

    monkeypatch.setattr(gpu_libs, "ensure_cuda_libraries", _preload)

    rewriter = Rewriter(LlmConfig(model_path=_model(tmp_path), n_threads=1))
    rewriter.load()

    assert calls == ["llama:0"]
