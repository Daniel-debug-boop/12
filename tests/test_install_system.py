from __future__ import annotations

import subprocess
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
