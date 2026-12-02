"""Hardware detection and tier selection for model downloads.

Tier is one of ``entry_cpu``, ``mid_tier``, ``gpu_ultra``. It is derived from
the host's GPU (nvidia-smi), CPU count and total RAM, and can be overridden
with ``--tier`` on the CLI.
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
from dataclasses import dataclass

log = logging.getLogger(__name__)

TIER_ORDER = {"entry_cpu": 0, "mid_tier": 1, "gpu_ultra": 2}


@dataclass
class HardwareInfo:
    cpu_count: int
    ram_gb: float
    gpu_name: str | None
    vram_gb: float
    tier: str


def _nvidia_smi() -> tuple[str | None, float]:
    if shutil.which("nvidia-smi") is None:
        return None, 0.0
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).decode(errors="replace").strip().splitlines()
    except (OSError, subprocess.SubprocessError):
        return None, 0.0
    if not out:
        return None, 0.0
    first = out[0].split(",")
    name = first[0].strip() if first else None
    try:
        vram_mb = float(first[1].strip()) if len(first) > 1 else 0.0
    except ValueError:
        vram_mb = 0.0
    return name, vram_mb / 1024.0


def _ram_gb() -> float:
    try:
        import psutil

        return psutil.virtual_memory().total / (1024 ** 3)
    except (ImportError, OSError, AttributeError) as exc:
        log.debug("psutil RAM probe failed: %s", exc)
    try:
        with open("/proc/meminfo", encoding="ascii", errors="replace") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    return kb / (1024 ** 2)
    except (OSError, ValueError, IndexError):
        pass
    return 0.0


def detect_hardware() -> HardwareInfo:
    gpu_name, vram_gb = _nvidia_smi()
    cpu_count = os.cpu_count() or 1
    ram_gb = _ram_gb()
    if gpu_name and vram_gb >= 4.0:
        tier = "gpu_ultra"
    elif ram_gb >= 8.0 and cpu_count >= 4:
        tier = "mid_tier"
    else:
        tier = "entry_cpu"
    return HardwareInfo(
        cpu_count=cpu_count,
        ram_gb=round(ram_gb, 2),
        gpu_name=gpu_name,
        vram_gb=round(vram_gb, 2),
        tier=tier,
    )


def physical_cores() -> int:
    """Best-effort physical (non-SMT) core count."""
    try:
        import psutil

        return max(1, psutil.cpu_count(logical=False) or psutil.cpu_count() or 1)
    except (ImportError, OSError, AttributeError) as exc:
        log.debug("psutil core probe failed: %s", exc)
    # Linux: count unique core ids
    try:
        cores = set()
        with open("/proc/cpuinfo", encoding="ascii", errors="replace") as fh:
            cid = None
            for line in fh:
                if line.startswith("core id"):
                    cid = line.split(":", 1)[-1].strip()
                elif line.strip() == "" and cid is not None:
                    cores.add(cid)
                    cid = None
            if cores:
                return len(cores)
    except OSError:
        pass
    return max(1, (os.cpu_count() or 4))


def tier_at_least(tier: str, minimum: str) -> bool:
    return TIER_ORDER.get(tier, 0) >= TIER_ORDER.get(minimum, 0)


__all__ = ["TIER_ORDER", "HardwareInfo", "detect_hardware", "tier_at_least"]