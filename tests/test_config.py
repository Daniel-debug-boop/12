"""Config loading, merging and validation."""

from __future__ import annotations

import io
import sys
import types
from pathlib import Path

import pytest

from aivoice import config as config_mod
from aivoice.config import Config, apply_overrides, data_root, load_config
from aivoice.errors import ConfigError


def test_defaults_load():
    cfg = load_config()
    assert isinstance(cfg, Config)
    assert cfg.audio.capture_rate == 16000
    assert cfg.audio.block_ms == 32
    assert cfg.runtime.mode == "assistant"
    assert cfg.vad.backend == "silero"
    assert cfg.tts.piper_noise_scale == 0.7
    assert cfg.tts.piper_noise_w_scale == 0.9
    assert cfg.tts.expressive_min_cores == 4


def test_yaml_merge(tmp_path: Path):
    p = tmp_path / "c.yaml"
    p.write_text("tts:\n  voice: am_michael\n  speed: 1.15\n", encoding="utf-8")
    cfg = load_config(p)
    assert cfg.tts.voice == "am_michael"
    assert cfg.tts.speed == 1.15
    assert cfg.audio.capture_rate == 16000  # untouched default


def test_hybrid_voice_config_loads():
    cfg = load_config(config_mod.PROJECT_ROOT / "config" / "clone.example.yaml")

    assert cfg.tts.backend == "piper"
    assert cfg.tts.expressive_min_cores == 4
    assert cfg.tts.expressive_worker_command
    assert not cfg.tts.expressive_command


def test_env_override():
    cfg = load_config(environ={"AIVOICE__TTS__VOICE": "bf_emma", "AIVOICE__LLM__MAX_TOKENS": "42"})
    assert cfg.tts.voice == "bf_emma"
    assert cfg.llm.max_tokens == 42


def test_cli_override():
    cfg = load_config(overrides=["runtime.mode=translate", "tts.speed=0.9"])
    assert cfg.runtime.mode == "translate"
    assert cfg.tts.speed == 0.9


def test_unknown_key_is_rejected(tmp_path: Path):
    p = tmp_path / "bad.yaml"
    p.write_text("tts:\n  voyce: nope\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="unknown config key"):
        load_config(p)


def test_bad_mode_rejected():
    with pytest.raises(ConfigError, match="runtime.mode"):
        load_config(overrides=["runtime.mode=shout"])


def test_bad_expressive_threshold_rejected():
    with pytest.raises(ConfigError, match="expressive routing thresholds"):
        load_config(overrides=["tts.expressive_min_cores=0"])


def test_expressive_command_modes_are_mutually_exclusive():
    with pytest.raises(ConfigError, match="configure only one"):
        load_config(
            overrides=[
                'tts.expressive_command=["python","single.py"]',
                'tts.expressive_worker_command=["python","worker.py"]',
            ]
        )


def test_expressive_routing_requires_piper_backend():
    with pytest.raises(ConfigError, match="requires tts.backend=piper"):
        load_config(
            overrides=[
                "tts.backend=command",
                'tts.command=["python","tts.py"]',
                'tts.expressive_worker_command=["python","worker.py"]',
            ]
        )


def test_silero_requires_32ms_blocks():
    with pytest.raises(ConfigError, match="32 ms"):
        load_config(overrides=["audio.block_ms=20"])


def test_bad_type_rejected():
    with pytest.raises(ConfigError, match="expected integer"):
        load_config(overrides=["llm.max_tokens=lots"])


def test_overrides_do_not_mutate_input():
    base = {"tts": {"voice": "af_heart"}}
    out = apply_overrides(base, ["tts.voice=af_bella"])
    assert out["tts"]["voice"] == "af_bella"
    assert base["tts"]["voice"] == "af_heart"


def test_data_root_env_override(tmp_path: Path):
    # tmp_path has no pyproject.toml, so the override win is observable.
    assert data_root(environ={"AIVOICE_ROOT": str(tmp_path)}) == tmp_path


def test_data_root_source_checkout():
    # Tests run from the source checkout, so the default root holds the repo.
    root = data_root(environ={})
    assert (root / "pyproject.toml").exists() or (root / "config").is_dir()


def test_data_root_home_fallback(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(config_mod, "_SRC_ROOT", tmp_path / "no-such-checkout")
    monkeypatch.setenv("HOME", str(tmp_path))
    assert config_mod.data_root(environ={}) == tmp_path / ".aivoice"


def test_seed_creates_starter_files(tmp_path: Path, monkeypatch):
    import json

    monkeypatch.setattr(config_mod, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(config_mod, "DEFAULT_CONFIG_PATH", tmp_path / "config" / "default.yaml")

    cfg = load_config()
    assert isinstance(cfg, Config)

    starter = tmp_path / "config" / "default.yaml"
    glossary = tmp_path / "config" / "glossary.json"
    assert starter.exists() and glossary.exists()

    # the seeded YAML must round-trip through the loader
    cfg2 = load_config()
    assert cfg2.tts.voice == cfg.tts.voice

    # idempotent: user edits are never rewritten
    before = starter.read_text(encoding="utf-8")
    load_config()
    assert starter.read_text(encoding="utf-8") == before

    raw = json.loads(glossary.read_text(encoding="utf-8"))
    assert raw["terms"] and raw["protected_patterns"]


# --------------------------------------------------------------------------- #
# GPU backend probing, headroom and the licence gate
# --------------------------------------------------------------------------- #

def test_oci_requires_config_file_and_client(tmp_path: Path, monkeypatch):
    """OCI needs credentials *and* a client; a bare install is not a backend."""
    monkeypatch.setattr(config_mod, "_BACKENDS", None)
    monkeypatch.setenv("OCI_CLI_CONFIG_FILE", str(tmp_path / "missing" / "config"))
    monkeypatch.setitem(sys.modules, "oci", types.ModuleType("oci"))
    assert config_mod._probe_gpu_backends(refresh=True)["oci"] is False

    cfg = tmp_path / "config"
    cfg.write_text("[DEFAULT]\nregion=us-ashburn-1\n", encoding="utf-8")
    monkeypatch.setenv("OCI_CLI_CONFIG_FILE", str(cfg))
    assert config_mod._probe_gpu_backends(refresh=True)["oci"] is True


def test_oci_can_be_disabled(tmp_path: Path, monkeypatch):
    cfg = tmp_path / "config"
    cfg.write_text("[DEFAULT]\nregion=us-ashburn-1\n", encoding="utf-8")
    monkeypatch.setenv("OCI_CLI_CONFIG_FILE", str(cfg))
    monkeypatch.setenv("AIVOICE_DISABLE_OCI", "1")
    monkeypatch.setitem(sys.modules, "oci", types.ModuleType("oci"))
    assert config_mod._probe_gpu_backends(refresh=True)["oci"] is False


def test_suggest_backend_gates_on_terms(monkeypatch):
    """Without recorded Gemma Terms acceptance no backend may load the model."""
    monkeypatch.setattr(config_mod, "_BACKENDS", {"oci": True})
    assert config_mod.suggest_llm_backend(free_vram_mb=0, free_ram_mb=16000) == "cpu"
    assert (
        config_mod.suggest_llm_backend(
            free_vram_mb=0, free_ram_mb=16000, accept_terms=True
        )
        == "oci"
    )


def test_suggest_backend_prefers_local_gpu_over_oci(monkeypatch):
    monkeypatch.setattr(
        config_mod, "_BACKENDS", {"cuda": True, "oci": True, "metal": False}
    )
    assert (
        config_mod.suggest_llm_backend(
            free_vram_mb=0, free_ram_mb=16000, accept_terms=True
        )
        == "cuda"
    )


def test_suggest_backend_returns_cpu_without_headroom(monkeypatch):
    monkeypatch.setattr(config_mod, "_BACKENDS", {"cuda": True})
    assert (
        config_mod.suggest_llm_backend(
            free_vram_mb=0, free_ram_mb=10, accept_terms=True
        )
        == "cpu"
    )


def test_headroom_subtracts_footprints_and_buffer():
    # 3686 MB pool - (806 + 354 + 140) MB of models - 256 MB safety buffer.
    assert config_mod.headroom_budget(2662, 1024, gemma_1b_q4km=True,
                                      kokoro_82m=True, whispertiny=True) == 2130
    # The budget grows with the machine instead of being capped at 2662 MB.
    assert config_mod.headroom_budget(8000, 8000) == 16000 - 256


def test_free_ram_fallback_counts_reclaimable_pages(monkeypatch):
    """Pre-3.14 kernels: MemFree + Buffers + Cached is available, not used."""
    meminfo = (
        "MemTotal:       16000000 kB\n"
        "MemFree:         4000000 kB\n"
        "Buffers:          500000 kB\n"
        "Cached:          1500000 kB\n"
    )
    real_open = open

    def fake_open(path, *args, **kwargs):
        if path == "/proc/meminfo":
            return io.StringIO(meminfo)
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr("builtins.open", fake_open)
    assert config_mod._free_ram_mb() == 5859  # 6000000 kB


def test_free_ram_reads_memavailable(monkeypatch):
    """The value column is "  4135176 kB"; int() on it used to raise."""
    meminfo = "MemTotal:        4194304 kB\nMemAvailable:    4135176 kB\n"
    monkeypatch.setattr("builtins.open", lambda *a, **k: io.StringIO(meminfo))
    assert config_mod._free_ram_mb() == 4135176 // 1024


def test_free_ram_unknown_returns_zero(monkeypatch):
    def boom(*_a, **_k):
        raise OSError("no /proc/meminfo")

    monkeypatch.setattr("builtins.open", boom)
    assert config_mod._free_ram_mb() == 0


def test_llm_backend_validation():
    cfg = Config()
    for name in ("auto", "cpu", "cuda", "rocm", "vulkan", "metal", "oci"):
        cfg.llm.backend = name
        cfg.validate()  # every accepted name must pass
    cfg.llm.backend = "opencl"
    with pytest.raises(ConfigError):
        cfg.validate()


def test_gpu_layers_follow_backend(monkeypatch):
    assert config_mod.gpu_layers_for("cuda") == -1
    assert config_mod.gpu_layers_for("metal") == -1
    # A remote GPU cannot hold this process's layers.
    assert config_mod.gpu_layers_for("oci") == 0
    assert config_mod.gpu_layers_for("cpu") == 0
    # `auto` follows the host: a box with a GPU offloads, a CPU-only box does not.
    monkeypatch.setattr(
        config_mod,
        "_probe_gpu_backends",
        lambda **_: {"cuda": True, "rocm": False, "vulkan": False, "metal": False, "oci": False},
    )
    assert config_mod.gpu_layers_for("auto") == -1
    monkeypatch.setattr(
        config_mod,
        "_probe_gpu_backends",
        lambda **_: dict.fromkeys(("cuda", "rocm", "vulkan", "metal", "oci"), False),
    )
    assert config_mod.gpu_layers_for("auto") == 0


def test_effective_defaults_match_dataclass_defaults():
    """The shipped YAML and the dataclass defaults must agree."""
    assert load_config() == Config()


def test_seeded_defaults_match_dataclass_defaults(tmp_path: Path, monkeypatch):
    """A fresh install (seeded starter) must match the dataclass defaults."""
    monkeypatch.setattr(config_mod, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(config_mod, "DEFAULT_CONFIG_PATH", tmp_path / "config" / "default.yaml")
    assert load_config() == Config()


def test_partial_config_inherits_dataclass_defaults(tmp_path: Path):
    """A partial config keeps dataclass defaults for every missing key."""
    p = tmp_path / "partial.yaml"
    p.write_text("tts:\n  voice: am_michael\n", encoding="utf-8")
    cfg = load_config(p)
    base = Config()
    base.tts.voice = "am_michael"
    assert cfg == base


def test_legacy_unversioned_config_inherits_dataclass_defaults(tmp_path: Path):
    """A migrated/unversioned config still resolves to the current defaults."""
    p = tmp_path / "legacy.yaml"
    p.write_text("tts:\n  voice: am_michael\n", encoding="utf-8")
    cfg = load_config(p)
    base = Config()
    base.tts.voice = "am_michael"
    assert cfg == base


def test_cuda_available_accepts_a_driver_only_host(monkeypatch):
    """A Colab T4 has nvidia-smi but no CUDA SDK: it must still count as CUDA."""
    monkeypatch.delenv("CUDA_HOME", raising=False)
    monkeypatch.setattr(config_mod, "_pkg_config_exists", lambda *_: False)
    monkeypatch.setattr(
        config_mod.shutil, "which", lambda name: "/usr/bin/nvidia-smi" if name == "nvidia-smi" else None
    )
    assert config_mod._cuda_available() is True
