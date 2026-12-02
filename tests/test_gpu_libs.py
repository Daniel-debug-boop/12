from __future__ import annotations

import types
from pathlib import Path

from aivoice import gpu_libs


def _fake_torch(tmp_path: Path) -> Path:
    """A site-packages tree shaped like `pip install torch` on a GPU box."""
    site = tmp_path / "site-packages"
    package = site / "torch"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    for name in ("cublas", "cudnn", "cuda_runtime"):
        (site / "nvidia" / name / "lib").mkdir(parents=True)
    return site


def test_torch_bundled_nvidia_dirs_are_found(tmp_path, monkeypatch):
    site = _fake_torch(tmp_path)
    monkeypatch.syspath_prepend(str(site))
    dirs = gpu_libs.torch_nvidia_lib_dirs()
    assert dirs == [
        str(site / "nvidia" / "cublas" / "lib"),
        str(site / "nvidia" / "cuda_runtime" / "lib"),
        str(site / "nvidia" / "cudnn" / "lib"),
    ]


def test_no_torch_means_no_bundled_dirs(monkeypatch):
    monkeypatch.setattr(gpu_libs.importlib.util, "find_spec", lambda name: None)
    assert gpu_libs.torch_nvidia_lib_dirs() == []


def test_broken_torch_spec_is_not_fatal(monkeypatch):
    def boom(name):
        raise ValueError("torch.__spec__ is None")

    monkeypatch.setattr(gpu_libs.importlib.util, "find_spec", boom)
    assert gpu_libs.torch_nvidia_lib_dirs() == []


def test_cuda_lib_dirs_include_cuda_home(tmp_path, monkeypatch):
    cuda_home = tmp_path / "cuda"
    (cuda_home / "lib64").mkdir(parents=True)
    monkeypatch.setenv("CUDA_HOME", str(cuda_home))
    monkeypatch.setattr(gpu_libs, "torch_nvidia_lib_dirs", list)
    assert str(cuda_home / "lib64") in gpu_libs.cuda_lib_dirs()


def test_ensure_returns_nothing_when_no_libraries_exist(monkeypatch):
    monkeypatch.setattr(gpu_libs, "cuda_lib_dirs", list)
    assert gpu_libs.ensure_cuda_libraries() == []


def test_ensure_preloads_libraries_without_raising(tmp_path, monkeypatch):
    """A directory of bogus .so files must be reported, never crash the load."""
    libdir = tmp_path / "lib"
    libdir.mkdir()
    (libdir / "libcublas.so.12").write_bytes(b"not a library")
    monkeypatch.setattr(gpu_libs, "cuda_lib_dirs", lambda: [str(libdir)])
    monkeypatch.setattr(gpu_libs.sys, "platform", "linux")
    assert gpu_libs.ensure_cuda_libraries() == [str(libdir)]


def test_windows_path_uses_add_dll_directory(tmp_path, monkeypatch):
    libdir = tmp_path / "lib"
    libdir.mkdir()
    seen: list[str] = []
    fake_os = types.SimpleNamespace(add_dll_directory=seen.append)
    monkeypatch.setattr(gpu_libs, "cuda_lib_dirs", lambda: [str(libdir)])
    monkeypatch.setattr(gpu_libs.sys, "platform", "win32")
    monkeypatch.setattr(gpu_libs, "os", fake_os)
    assert gpu_libs.ensure_cuda_libraries() == [str(libdir)]
    assert seen == [str(libdir)]
