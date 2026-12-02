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


def test_cuda_probe_accepts_an_nvidia_driver(monkeypatch) -> None:
    monkeypatch.setattr(config_mod, "_pkg_config_exists", lambda *args: False)
    monkeypatch.delenv("CUDA_HOME", raising=False)
    monkeypatch.setattr(
        config_mod.shutil,
        "which",
        lambda name: "/usr/bin/nvidia-smi" if name == "nvidia-smi" else None,
    )
    assert config_mod._cuda_available() is True


def test_cuda_probe_rejects_a_host_without_cuda(monkeypatch) -> None:
    monkeypatch.setattr(config_mod, "_pkg_config_exists", lambda *args: False)
    monkeypatch.delenv("CUDA_HOME", raising=False)
    monkeypatch.setattr(config_mod.shutil, "which", lambda name: None)
    assert config_mod._cuda_available() is False


def test_default_yaml_enables_gpu_auto_detection() -> None:
    import yaml

    from aivoice.config import PROJECT_ROOT, SttConfig

    raw = yaml.safe_load((PROJECT_ROOT / "config" / "default.yaml").read_text(encoding="utf-8"))
    assert raw["stt"]["device"] == "auto"
    assert raw["stt"]["compute_type"] == "auto"
    assert SttConfig().device == "auto"
    assert SttConfig().compute_type == "auto"


def test_auto_backend_offloads_to_a_local_gpu(monkeypatch) -> None:
    from aivoice.config import gpu_layers_for

    monkeypatch.setattr(config_mod, "local_gpu_present", lambda: True)
    assert gpu_layers_for("auto") == -1


def test_auto_backend_stays_on_cpu_without_a_gpu(monkeypatch) -> None:
    from aivoice.config import gpu_layers_for

    monkeypatch.setattr(config_mod, "local_gpu_present", lambda: False)
    assert gpu_layers_for("auto") == 0
    assert gpu_layers_for("cpu") == 0
    assert gpu_layers_for("oci") == 0


def test_stt_auto_uses_cuda_when_ctranslate2_sees_a_gpu(monkeypatch) -> None:
    from aivoice.stages import stt as stt_mod

    monkeypatch.setattr(stt_mod, "_cuda_devices", lambda: 1)
    assert stt_mod.resolve_runtime("auto", "auto") == ("cuda", "float16")
    assert stt_mod.resolve_runtime("cpu", "int8") == ("cpu", "int8")
    assert stt_mod.resolve_runtime("auto", "int8_float16") == ("cuda", "int8_float16")


def test_stt_auto_falls_back_to_cpu_without_a_gpu(monkeypatch) -> None:
    from aivoice.stages import stt as stt_mod

    monkeypatch.setattr(stt_mod, "_cuda_devices", lambda: 0)
    assert stt_mod.resolve_runtime("auto", "auto") == ("cpu", "int8")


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
