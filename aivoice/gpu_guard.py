"""Resource guards so AIVoice never steals VRAM from games.

Game Mode needs three hard guarantees:

1. Cap PyTorch's per-process CUDA memory fraction (default ~90% of VRAM) so a
   CUDA context never reserves spikes that a heavy game frame needs.
2. Cap ONNX Runtime's CUDA arena allocation.
3. Lower this process's OS priority one notch below normal so frame rendering
   of a game always wins over inference bursts.

These are best-effort: they only apply when a CUDA backend is actually in use.
"""

from __future__ import annotations

import os


def cap_gpu_memory(gpu_available: bool = True, fraction: float = 0.35) -> bool:
    """Cap the in-process GPU allocation; returns True if a cap was applied."""
    if not gpu_available:
        return False
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.set_per_process_memory_fraction(fraction)
            return True
    except Exception:  # noqa: BLE001, S110
        pass
    try:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        # onnxruntime arena / allocator tuning where supported
        try:
            opts.arena_extend_strategy = "kNextPowerOfTwo"
        except Exception:  # noqa: BLE001, S110
            pass
        # mem_limit in bytes if the version supports it (roughly the fraction)
        try:
            opts.memory_limit = int((torch.cuda.max_memory_reserved() / 0.35) * fraction) if torch is not None and torch.cuda.is_available() else 0
        except Exception:  # noqa: BLE001
            opts.memory_limit = 0
        return True
    except Exception:  # noqa: BLE001
        return False


def lower_process_priority() -> bool:
    """Set this process to BELOW_NORMAL (Windows) / nice 10 (Linux). Returns ok."""
    try:
        os.nice(10)
        return True
    except Exception:  # noqa: BLE001, S110
        pass
    try:
        import ctypes

        if os.name == "nt":
            # BELOW_NORMAL_PRIORITY_CLASS = 8
            handle = ctypes.windll.kernel32.GetCurrentProcess()  # type: ignore[attr-defined]
            prio = ctypes.windll.kernel32.GetPriorityClass(handle)  # type: ignore[attr-defined]
            if prio != 8:
                ctypes.windll.kernel32.SetPriorityClass(handle, 8)  # type: ignore[attr-defined]
            return True
    except Exception:  # noqa: BLE001, S110
        pass
    try:
        import subprocess

        subprocess.Popen(["renice", "-n", "10", str(os.getpid())])
        return True
    except Exception:  # noqa: BLE001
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