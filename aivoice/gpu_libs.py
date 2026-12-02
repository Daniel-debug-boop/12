"""Make a virtualenv see the CUDA runtime that torch (or the driver) installed.

``ctranslate2`` and the llama.cpp CUDA wheel ``dlopen`` ``libcublas.so.12``,
``libcudart.so.12`` and ``libcudnn*.so`` by soname.  A plain venv inherits none
of torch's ``nvidia-*`` packages, and the dynamic loader never searches
site-packages, so a GPU box fails with ``libcublas.so.12 is not found`` even
though the libraries are installed.

This module finds those directories and preloads the libraries with
``RTLD_GLOBAL``, which makes the later soname lookups resolve.  Every failure
here is non-fatal: callers fall back to the CPU, they never crash on startup.
"""

from __future__ import annotations

import ctypes
import glob
import importlib.util
import logging
import os
import sys
from pathlib import Path

log = logging.getLogger(__name__)

# Globbed, not spelled out: cuDNN ships as .so.8 or .so.9 depending on the torch
# build, and the loader only needs *a* matching library to be resident.
_PRELOAD_PATTERNS: tuple[str, ...] = (
    "libcudart.so*",
    "libcublas.so*",
    "libcublasLt.so*",
    "libnvrtc.so*",
    "libcudnn.so*",
)


def torch_nvidia_lib_dirs() -> list[str]:
    """``nvidia/*/lib`` directories bundled in torch's wheel, if torch is here."""
    try:
        spec = importlib.util.find_spec("torch")
    except (ImportError, ValueError) as exc:  # a broken torch install must not raise
        log.debug("torch spec lookup failed: %s", exc)
        return []
    if spec is None or not spec.origin:
        return []
    site_packages = Path(spec.origin).parent.parent
    return sorted(path for path in glob.glob(str(site_packages / "nvidia" / "*" / "lib")) if os.path.isdir(path))


def cuda_lib_dirs() -> list[str]:
    """Every directory worth searching for the CUDA runtime, best first."""
    dirs = torch_nvidia_lib_dirs()
    for prefix in (os.environ.get("CUDA_HOME"), "/usr/local/cuda"):
        if not prefix:
            continue
        lib = os.path.join(prefix, "lib64")
        if os.path.isdir(lib):
            dirs.append(lib)
    return list(dict.fromkeys(dirs))


def ensure_cuda_libraries() -> list[str]:
    """Preload the CUDA runtime so soname lookups work; returns the dirs used."""
    dirs = cuda_lib_dirs()
    if not dirs:
        return []
    if sys.platform == "win32":  # Windows resolves DLLs per-process, not by soname
        add = getattr(os, "add_dll_directory", None)
        if add is not None:
            for directory in dirs:
                try:
                    add(directory)
                except OSError as exc:
                    log.debug("add_dll_directory(%s) failed: %s", directory, exc)
        return dirs
    mode = getattr(ctypes, "RTLD_GLOBAL", 0)
    for pattern in _PRELOAD_PATTERNS:
        for directory in dirs:
            for library in sorted(glob.glob(os.path.join(directory, pattern))):
                try:
                    ctypes.CDLL(library, mode=mode)
                except OSError as exc:
                    log.debug("could not preload %s: %s", library, exc)
    return dirs


__all__ = ["cuda_lib_dirs", "ensure_cuda_libraries", "torch_nvidia_lib_dirs"]
