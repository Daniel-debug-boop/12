"""Adaptive voice intelligence: noise + speech + hardware -> stage overrides."""

from __future__ import annotations

import pytest

from aivoice import adaptive
from aivoice import config as config_mod


def test_clean_turn_keeps_denoise_and_puts_llm_on_gpu(monkeypatch):
    monkeypatch.setattr(config_mod, "_BACKENDS", {"cuda": True})
    overrides = adaptive.decide_adaptive(
        snr_db=35.0,
        stt_confidence=-0.2,
        recognized=True,
        denoise_strength=0.75,
        llm_enabled=True,
        llm_accepts_terms=True,
        free_vram_mb=8000,
        free_ram_mb=8000,
    )
    # Clean speech: no denoise raise, LLM offloaded to the local GPU.
    assert overrides["denoise.strength"] == pytest.approx(0.75)
    assert overrides["llm.backend"] == "cuda"
    assert "llm.enabled" not in overrides


def test_noisy_turn_raises_the_denoise_gate(monkeypatch):
    monkeypatch.setattr(config_mod, "_BACKENDS", {"cuda": True})
    overrides = adaptive.decide_adaptive(
        snr_db=8.0,  # below the adaptive threshold
        stt_confidence=-0.2,
        recognized=True,
        denoise_strength=0.75,
        llm_enabled=True,
        llm_accepts_terms=True,
        free_vram_mb=8000,
        free_ram_mb=8000,
    )
    # 0.75 * 2 = 1.5 -> clamped to the adaptive ceiling of 0.9.
    assert overrides["denoise.strength"] == pytest.approx(0.9)


def test_clean_turn_does_not_raise_denoise(monkeypatch):
    monkeypatch.setattr(config_mod, "_BACKENDS", {"cuda": True})
    overrides = adaptive.decide_adaptive(
        snr_db=28.0,
        stt_confidence=-0.2,
        recognized=True,
        denoise_strength=0.75,
        llm_enabled=True,
        llm_accepts_terms=True,
        free_vram_mb=8000,
        free_ram_mb=8000,
    )
    assert overrides["denoise.strength"] == pytest.approx(0.75)


def test_unrecognised_turn_disables_the_rewrite(monkeypatch):
    monkeypatch.setattr(config_mod, "_BACKENDS", {"cuda": True})
    overrides = adaptive.decide_adaptive(
        snr_db=30.0,
        stt_confidence=0.0,
        recognized=False,
        denoise_strength=0.75,
        llm_enabled=True,
        llm_accepts_terms=True,
        free_vram_mb=8000,
        free_ram_mb=8000,
    )
    assert overrides["llm.enabled"] is False


def test_opt_out_of_the_rewrite_keeps_it_off(monkeypatch):
    monkeypatch.setattr(config_mod, "_BACKENDS", {"cuda": True})
    overrides = adaptive.decide_adaptive(
        snr_db=30.0,
        stt_confidence=-0.2,
        recognized=True,
        denoise_strength=0.75,
        llm_enabled=False,
        llm_accepts_terms=True,
        free_vram_mb=8000,
        free_ram_mb=8000,
    )
    assert overrides["llm.enabled"] is False


def test_low_resource_host_keeps_the_llm_off(monkeypatch):
    monkeypatch.setattr(config_mod, "_BACKENDS", {"cuda": True})
    overrides = adaptive.decide_adaptive(
        snr_db=30.0,
        stt_confidence=-0.2,
        recognized=True,
        denoise_strength=0.75,
        llm_enabled=True,
        llm_accepts_terms=True,
        free_vram_mb=0,
        free_ram_mb=10,
    )
    assert overrides["llm.enabled"] is False
    assert "llm.backend" not in overrides


def test_gemma_terms_gate_forces_cpu(monkeypatch):
    monkeypatch.setattr(config_mod, "_BACKENDS", {"cuda": True})
    overrides = adaptive.decide_adaptive(
        snr_db=30.0,
        stt_confidence=-0.2,
        recognized=True,
        denoise_strength=0.75,
        llm_enabled=True,
        llm_accepts_terms=False,
        free_vram_mb=8000,
        free_ram_mb=8000,
    )
    assert overrides["llm.enabled"] is False


def test_adaptive_config_defaults_are_valid():
    cfg = config_mod.Config()
    assert cfg.adaptive.enabled is True
    assert cfg.adaptive.noise_snr_db == 15.0
    assert cfg.adaptive.denoise_strength_max == 0.9
    cfg.validate()


def test_low_resource_swaps_the_slow_tts_engine(monkeypatch):
    monkeypatch.setattr(config_mod, "_BACKENDS", {"cuda": True})
    overrides = adaptive.decide_adaptive(
        snr_db=30.0,
        stt_confidence=-0.2,
        recognized=True,
        denoise_strength=0.75,
        llm_enabled=True,
        llm_accepts_terms=True,
        tts_backend="kokoro",
        piper_available=True,
        free_vram_mb=0,
        free_ram_mb=10,
    )
    assert overrides["llm.enabled"] is False
    assert overrides["tts.backend"] == "piper"


def test_low_resource_keeps_the_configured_tts_without_piper(monkeypatch):
    monkeypatch.setattr(config_mod, "_BACKENDS", {"cuda": True})
    overrides = adaptive.decide_adaptive(
        snr_db=30.0,
        stt_confidence=-0.2,
        recognized=True,
        llm_enabled=True,
        llm_accepts_terms=True,
        tts_backend="kokoro",
        piper_available=False,
        free_vram_mb=0,
        free_ram_mb=10,
    )
    assert overrides["llm.enabled"] is False
    assert "tts.backend" not in overrides


def test_overrides_do_not_leak_into_later_turns():
    cfg = config_mod.Config()
    overrides = adaptive.decide_adaptive(
        snr_db=8.0,  # noisy: the denoise gate is raised
        stt_confidence=-0.2,
        recognized=True,
        denoise_strength=cfg.denoise.strength,
        llm_enabled=cfg.llm.enabled,
        piper_available=False,
    )
    assert overrides["denoise.strength"] == pytest.approx(0.9)
    previous = adaptive.apply_overrides(cfg, overrides)
    assert cfg.denoise.strength == pytest.approx(0.9)

    # End of turn: the pre-turn settings are back, so the next turn is clean.
    adaptive.restore_overrides(cfg, previous)
    assert cfg.denoise.strength == pytest.approx(0.75)
    assert cfg.llm.enabled is True
    assert previous["denoise.strength"] == pytest.approx(0.75)


def test_meeting_apps_map_to_the_teams_profile():
    from aivoice.autoprofile import ActiveWindow, classify

    assert classify(ActiveWindow("ms-teams", "Standup")) == "teams"
    assert classify(ActiveWindow("Slack", "Huddle")) == "teams"
    assert classify(ActiveWindow("Zoom", "Weekly")) == "zoom"


def test_adaptive_config_rejects_out_of_range_noise_snr(monkeypatch):
    from aivoice.errors import ConfigError

    cfg = config_mod.Config()
    cfg.adaptive.noise_snr_db = 99.0
    with pytest.raises(ConfigError):
        cfg.validate()
