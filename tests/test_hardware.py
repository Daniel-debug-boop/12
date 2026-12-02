"""Hardware detection, tiering and LLM backend headroom."""

from __future__ import annotations

from aivoice import config as config_mod
from aivoice import hardware
from aivoice.config import Config, headroom_budget, suggest_llm_backend


def test_detect_hardware_returns_a_valid_info() -> None:
    info = hardware.detect_hardware()
    assert isinstance(info, hardware.HardwareInfo)
    assert info.cpu_count >= 1
    assert info.ram_gb >= 0
    assert info.gpu_name is None or isinstance(info.gpu_name, str)
    assert info.vram_gb >= 0
    assert info.tier in {"entry_cpu", "mid_tier", "gpu_ultra"}


def test_tier_ordering_is_total() -> None:
    assert hardware.tier_at_least("entry_cpu", "entry_cpu")
    assert hardware.tier_at_least("mid_tier", "entry_cpu")
    assert hardware.tier_at_least("gpu_ultra", "mid_tier")
    assert not hardware.tier_at_least("entry_cpu", "mid_tier")
    assert not hardware.tier_at_least("mid_tier", "gpu_ultra")


def test_physical_cores_is_positive() -> None:
    assert hardware.physical_cores() >= 1


def test_headroom_subtracts_model_footprints_and_buffer() -> None:
    # 3686 MB pool - (806 + 354 + 140) MB of models - 256 MB safety buffer.
    assert headroom_budget(2662, 1024, gemma_1b_q4km=True, kokoro_82m=True, whispertiny=True) == 2130
    assert headroom_budget(8000, 8000) == 16000 - 256


def test_suggest_backend_returns_cpu_without_headroom(monkeypatch) -> None:
    monkeypatch.setattr(config_mod, "_BACKENDS", {"cuda": True})
    assert suggest_llm_backend(free_vram_mb=0, free_ram_mb=10, accept_terms=True) == "cpu"


def test_suggest_backend_prefers_local_gpu_over_remote(monkeypatch) -> None:
    monkeypatch.setattr(config_mod, "_BACKENDS", {"cuda": True, "oci": True, "metal": False})
    assert suggest_llm_backend(free_vram_mb=0, free_ram_mb=16000, accept_terms=True) == "cuda"


def test_llm_backend_is_validated() -> None:
    cfg = Config()
    for name in ("auto", "cpu", "cuda", "rocm", "vulkan", "metal", "oci"):
        cfg.llm.backend = name
        cfg.validate()  # every accepted name must pass
    cfg.llm.backend = "opencl"
    from aivoice.errors import ConfigError

    try:
        cfg.validate()
    except ConfigError:
        pass
    else:  # pragma: no cover - the assertion above is the real check
        raise AssertionError("opencl backend should be rejected")
