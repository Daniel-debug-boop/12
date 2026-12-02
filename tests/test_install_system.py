from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "install_system.sh"


def _run(*args: str, timeout: int = 90) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(SCRIPT), *args],
        cwd=REPO,
        check=False,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def test_script_exists_and_is_executable() -> None:
    assert SCRIPT.is_file()
    assert SCRIPT.read_text(encoding="utf-8").startswith("#!/usr/bin/env bash")
    assert SCRIPT.stat().st_mode & 0o111


def test_syntax_is_valid() -> None:
    result = subprocess.run(
        ["bash", "-n", str(SCRIPT)], cwd=REPO, capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr


def test_help_documents_the_offline_paths() -> None:
    result = _run("--help")
    assert result.returncode == 0, result.stderr
    for flag in ("--with-llm", "--prepack", "--from-prepackage", "--dry-run"):
        assert flag in result.stdout
    # The one-click behaviour lives here now; there is no second installer.
    assert not (REPO / "scripts" / "setup_oneclick.sh").exists()


def test_unknown_option_fails_loudly() -> None:
    result = _run("--not-a-flag")
    assert result.returncode == 2
    assert "unknown option" in result.stderr


def test_dry_run_is_offline_and_creates_nothing(tmp_path: Path) -> None:
    """The dry run describes the plan without touching disk or the network."""
    venv = tmp_path / "venv"
    cache = tmp_path / "cache"
    result = _run(
        "--dry-run",
        "--no-apt",
        "--skip-models",
        "--no-llm",
        "--no-piper",
        "--venv",
        str(venv),
        "--cache",
        str(cache),
    )
    assert result.returncode == 0, result.stderr
    assert "[dry-run]" in result.stdout
    assert not venv.exists()
    assert not cache.exists()


def test_prepack_dry_run_plans_a_bundle(tmp_path: Path) -> None:
    bundle = tmp_path / "bundle"
    result = _run(
        "--dry-run",
        "--no-apt",
        "--skip-models",
        "--no-llm",
        "--no-piper",
        "--venv",
        str(tmp_path / "venv"),
        "--cache",
        str(tmp_path / "cache"),
        "--prepack",
        str(bundle),
    )
    assert result.returncode == 0, result.stderr
    assert "prepacking a portable bundle" in result.stdout
    assert not bundle.exists()


def _prebuilt_filter_source() -> str:
    """The Python that runs inside ``find_prebuilt_wheel``, extracted verbatim."""
    text = SCRIPT.read_text(encoding="utf-8")
    body = text[text.index("find_prebuilt_wheel() {") :]
    start = body.index("<<'PY'\n") + len("<<'PY'\n")
    return body[start : body.index("\nPY\n", start)]


def _run_prebuilt_filter(tmp_path: Path, html: str) -> tuple[bool, str]:
    """Run the extracted filter against ``html``; True when it printed a wheel."""
    impl = tmp_path / "filter.py"
    impl.write_text(_prebuilt_filter_source(), encoding="utf-8")
    wrapper = tmp_path / "probe.py"
    wrapper.write_text(
        "import runpy, sys, urllib.request\n"
        "class _Response:\n"
        "    def read(self):\n"
        f"        return {html!r}.encode()\n"
        "urllib.request.urlopen = lambda *a, **k: _Response()\n"
        'sys.argv = ["probe", "https://index/whl/cu121", "cp312", "linux", "glibc", "0.3.19"]\n'
        f"runpy.run_path({str(impl)!r}, run_name='probe')\n",
        encoding="utf-8",
    )
    result = subprocess.run(
        [sys.executable, str(wrapper)], capture_output=True, text=True, check=False
    )
    return result.returncode == 0, result.stdout.strip()


def test_prebuilt_filter_accepts_abi_agnostic_cuda_wheels(tmp_path: Path) -> None:
    """`py3-none-manylinux` wheels must be accepted, or glibc hosts compile.

    The cu121 index ships `py3-none-manylinux_2_35_x86_64` wheels from 0.3.31
    on.  Demanding an exact `-cp312-` tag rejected every one of them, so
    `--with-llm` fell through to a 5-20 minute source build.
    """
    html = (
        '<a href="whl/cu121/llama-cpp-python/llama_cpp_python-0.3.35-'
        'py3-none-manylinux_2_35_x86_64.whl">x</a>'
        '<a href="whl/cu121/llama-cpp-python/llama_cpp_python-0.3.37-'
        'py3-none-manylinux_2_35_x86_64.whl">x</a>'
    )
    ok, out = _run_prebuilt_filter(tmp_path, html)
    assert ok, "the published CUDA wheel was rejected"
    # Newest first, so a 404 on the newest listed wheel still has a fallback.
    assert out.splitlines() == [
        "https://index/whl/cu121/llama-cpp-python/llama_cpp_python-0.3.37-py3-none-manylinux_2_35_x86_64.whl",
        "https://index/whl/cu121/llama-cpp-python/llama_cpp_python-0.3.35-py3-none-manylinux_2_35_x86_64.whl",
    ]


def test_prebuilt_filter_still_rejects_musl_for_glibc(tmp_path: Path) -> None:
    """A `linux_x86_64` (musl) wheel must stay rejected on a glibc host."""
    html = (
        '<a href="whl/cu121/llama-cpp-python/llama_cpp_python-0.3.35-'
        'py3-none-linux_x86_64.whl">x</a>'
    )
    ok, out = _run_prebuilt_filter(tmp_path, html)
    assert not ok and out == ""


def test_llm_wheel_resolution_is_libc_aware() -> None:
    """glibc hosts must reject the musl `linux_x86_64` wheels the index serves."""
    text = SCRIPT.read_text(encoding="utf-8")
    assert "manylinux" in text and "musl" in text
    assert "WHEEL_CACHE" in text
    assert "install-offline.sh" in text
    assert "sha256sums.txt" in text


def test_installer_explains_the_missing_release_instead_of_failing_obscurely() -> None:
    text = SCRIPT.read_text(encoding="utf-8")
    # A first run before the wheel is published is a normal state: the message
    # names the workflow to trigger, and the probe result is cached.
    assert "LLM_WHEEL_WORKFLOW" in text
    assert "llm-wheel-probe" in text
    assert "does not exist yet" in text
    # A newly published wheel must not be ignored for up to a day.
    assert "--refresh-wheel" in text
    assert "PROBE_TTL_MIN=5" in text


def test_build_script_builds_what_the_installer_expects() -> None:
    build = REPO / "scripts" / "build_llm_wheel.sh"
    assert build.is_file() and build.stat().st_mode & 0o111
    text = build.read_text(encoding="utf-8")
    assert "llama-cpp-python==" in text
    assert "sha256sum" in text and "index.txt" in text
