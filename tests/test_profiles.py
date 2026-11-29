from __future__ import annotations

from aivoice.autoprofile import apply_profile
from aivoice.config import Config


def test_fast_call_profile_disables_llm_and_uses_early_chunks():
    cfg = Config()

    applied = apply_profile(cfg, "fast_call")

    assert cfg.llm.enabled is False
    assert cfg.tts.first_chunk_min_chars == 8
    assert applied["llm.enabled"] is False


def test_accurate_rewrite_profile_runs_llm_without_grammatical_fast_skip():
    cfg = Config()

    apply_profile(cfg, "accurate_rewrite")

    assert cfg.llm.enabled is True
    assert cfg.llm.fast_skip.skip_if_grammatical is False
    assert cfg.llm.max_tokens == 48
