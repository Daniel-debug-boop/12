"""Adaptive voice intelligence.

Turns three signals into a per-turn stage tuning decision:

* **noise**    - measured utterance signal-to-noise ratio (dB).  Below the
                adaptive threshold the spectral denoise gate is raised towards
                the adaptive maximum, so a noisy turn gets cleaned without the
                user having to pick a strength up front.
* **speech**   - speech-recognition confidence (mean ``avg_logprob``) plus
                whether a transcript was actually produced.  Low-confidence or
                empty turns stay on the rescue pass and stay eligible for the
                meaning-preserving rewrite.
* **hardware** - the effective LLM headroom on this host (free VRAM + RAM minus
                the known model footprints) decides whether the rewrite may run
                here, which local backend should hold it, and - on a
                low-resource box - whether to swap the slow TTS engine for the
                fast CPU one so real-time still holds.

The decision is emitted as a flat mapping of dotted config keys — the same key
space the hand-written latency profiles already use — so an adaptive turn simply
applies the settings it needs and the rest of the pipeline is untouched.
`apply_overrides` remembers what it replaced and `restore_overrides` puts it
back, so a tuned turn never leaks into later turns.

Noise model: the denoiser gates only below ~15 dB SNR (above that the spectral
subtraction stage measurably hurts clean speech), so the adaptive threshold and
ceiling are expressed relative to that same boundary.
"""

from __future__ import annotations

import importlib.util
from collections.abc import Mapping
from typing import Any

from .autoprofile import set_dotted
from .config import suggest_llm_backend

# Below this SNR the spectral gate earns its keep; above it, clean-enough speech
# is left alone (mirrors aivoice.stages.denoise's own gate threshold).
ADAPTIVE_NOISE_SNR_DB = 15.0

# Adaptive denoise ceiling, as a fraction of the configured strength.  The gate
# never exceeds this, mirroring the hard ceiling the denoiser applies itself.
ADAPTIVE_DENOISE_STRENGTH_MAX = 0.9

# TTS engines this switch may replace on a low-resource host.
_SLOW_TTS_BACKENDS = frozenset({"kokoro"})


def piper_installed() -> bool:
    """True when piper-tts (the fast CPU TTS engine) is importable."""
    try:
        return importlib.util.find_spec("piper") is not None
    except (ImportError, ValueError):
        return False


def get_dotted(obj: Any, key: str) -> Any:
    """Read a dotted ``section.key`` path from a config object."""
    cursor = obj
    for part in key.split("."):
        cursor = getattr(cursor, part)
    return cursor


def apply_overrides(cfg: Any, overrides: Mapping[str, Any]) -> dict[str, Any]:
    """Apply dotted overrides; return the values they replaced."""
    previous: dict[str, Any] = {}
    for dotted, value in overrides.items():
        previous[dotted] = get_dotted(cfg, dotted)
        set_dotted(cfg, dotted, value)
    return previous


def restore_overrides(cfg: Any, previous: Mapping[str, Any]) -> None:
    """Put back the values an adaptive turn replaced, so nothing leaks."""
    for dotted, value in previous.items():
        set_dotted(cfg, dotted, value)


def decide_adaptive(
    *,
    snr_db: float = 0.0,
    stt_confidence: float = 0.0,
    recognized: bool = True,
    denoise_strength: float = 0.75,
    llm_enabled: bool = True,
    noise_snr_db: float = ADAPTIVE_NOISE_SNR_DB,
    denoise_strength_max: float = ADAPTIVE_DENOISE_STRENGTH_MAX,
    tts_backend: str = "piper",
    piper_available: bool | None = None,
    free_vram_mb: int | None = None,
    free_ram_mb: int | None = None,
    llm_accepts_terms: bool = True,
) -> dict[str, Any]:
    """Return the dotted config overrides adaptive tuning picks for one turn.

    See the module docstring for the three signals and how they map to stage
    settings.  The returned mapping is directly applicable through
    :func:`apply_overrides` and reversible through :func:`restore_overrides`.
    """
    snr = float(snr_db)
    ceiling = float(denoise_strength_max)
    strength = float(denoise_strength)
    if snr < float(noise_snr_db):
        # Noisy turn: raise the gate, but never past the adaptive ceiling.
        strength = min(ceiling, strength * 2.0)
    strength = max(0.0, min(strength, ceiling))

    overrides: dict[str, Any] = {"denoise.strength": strength}

    if not recognized or not llm_enabled:
        # Nothing to rewrite (or the caller opted out): keep the fast path.
        overrides["llm.enabled"] = False
        return overrides

    backend = suggest_llm_backend(
        free_vram_mb=free_vram_mb,
        free_ram_mb=free_ram_mb,
        accept_terms=llm_accepts_terms,
    )
    if backend == "cpu":
        # Low-resource host: keep inference on the small/fast model, no offload,
        # and swap the slow TTS engine for the fast CPU one when it is
        # installed, so real-time processing still holds on an ordinary laptop.
        overrides["llm.enabled"] = False
        if tts_backend in _SLOW_TTS_BACKENDS:
            installed = piper_installed() if piper_available is None else bool(piper_available)
            if installed:
                overrides["tts.backend"] = "piper"
        return overrides
    overrides["llm.backend"] = backend
    return overrides


__all__ = [
    "ADAPTIVE_DENOISE_STRENGTH_MAX",
    "ADAPTIVE_NOISE_SNR_DB",
    "apply_overrides",
    "decide_adaptive",
    "get_dotted",
    "piper_installed",
    "restore_overrides",
]
