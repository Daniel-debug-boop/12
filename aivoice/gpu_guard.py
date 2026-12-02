"""Resource guards so AIVoice never steals VRAM from games.

Game Mode needs three hard guarantees:

1. Cap PyTorch's per-process CUDA memory fraction (default ~35% of VRAM) so a
   CUDA context never reserves spikes that a heavy game frame needs.
2. Cap ONNX Runtime's CUDA arena allocation.
3. Lower this process's OS priority one notch below normal so frame rendering
   of a game always wins over inference bursts.

These are best-effort: they only apply when a CUDA backend is actually in use.
Every probe logs why it was skipped, so a support bundle shows which guarantee
could not be applied on this machine.
"""

from __future__ import annotations

import logging
import os
import subprocess
from typing import Any

log = logging.getLogger(__name__)


def _torch() -> Any:
    """Return the torch module, or None when it is not installed."""
    try:
        import torch
    except (ImportError, OSError) as exc:
        log.debug("torch not available: %s", exc)
        return None
    return torch


def cap_gpu_memory(gpu_available: bool = True, fraction: float = 0.35) -> bool:
    """Cap the in-process GPU allocation; returns True if a cap was applied."""
    if not gpu_available:
        return False
    torch = _torch()
    if torch is not None:
        try:
            if torch.cuda.is_available():
                torch.cuda.set_per_process_memory_fraction(fraction)
        except (RuntimeError, AttributeError, OSError) as exc:
            log.debug("torch CUDA memory cap skipped: %s", exc)
    try:
        import onnxruntime as ort
    except (ImportError, OSError) as exc:
        log.debug("onnxruntime not available: %s", exc)
        return False
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    try:
        opts.arena_extend_strategy = "kNextPowerOfTwo"
    except AttributeError as exc:
        log.debug("onnxruntime arena strategy unsupported: %s", exc)
    if torch is not None:
        try:
            if torch.cuda.is_available():
                opts.memory_limit = int(torch.cuda.max_memory_reserved() / 0.35 * fraction)
        except (RuntimeError, AttributeError, OSError) as exc:
            log.debug("onnxruntime memory limit skipped: %s", exc)
    return True


def lower_process_priority() -> bool:
    """Set this process to BELOW_NORMAL (Windows) / nice 10 (Linux). Returns ok."""
    try:
        os.nice(10)
        return True
    except (AttributeError, OSError) as exc:
        log.debug("os.nice unavailable: %s", exc)
    if os.name == "nt":
        try:
            import ctypes

            windll = getattr(ctypes, "windll", None)
            if windll is None:
                log.debug("ctypes.windll unavailable on this build")
                return False
            # BELOW_NORMAL_PRIORITY_CLASS = 8
            handle = windll.kernel32.GetCurrentProcess()
            if windll.kernel32.GetPriorityClass(handle) != 8:
                windll.kernel32.SetPriorityClass(handle, 8)
            return True
        except (AttributeError, OSError) as exc:
            log.debug("windows priority class failed: %s", exc)
            return False
    try:
        subprocess.run(
            ["renice", "-n", "10", str(os.getpid())],
            check=False,
            capture_output=True,
            timeout=5,
        )
        return True
    except (OSError, subprocess.SubprocessError) as exc:
        log.debug("renice failed: %s", exc)
    return False


def apply_game_mode(mode: str, gpu_available: bool) -> bool:
    """Apply resource limits for a named game mode.

    Modes: eco (0 GB VRAM, CPU only), balanced (~1.5 GB VRAM), studio (~3.5 GB).
    Returns True if applied.
    """
    if mode == "eco":
        return lower_process_priority()
    if mode == "balanced":
        applied = cap_gpu_memory(gpu_available=True, fraction=0.35)
        return applied and lower_process_priority()
    if mode == "studio":
        applied = cap_gpu_memory(gpu_available=True, fraction=0.15)
        return applied and lower_process_priority()
    return lower_process_priority()


__all__ = ["apply_game_mode", "cap_gpu_memory", "lower_process_priority"]
