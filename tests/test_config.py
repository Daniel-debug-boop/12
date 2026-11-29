"""Config loading, merging and validation."""

from __future__ import annotations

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
