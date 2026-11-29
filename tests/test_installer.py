from __future__ import annotations

import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "install.sh"


def _run(*args: str, timeout: int = 120) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(SCRIPT), *args],
        cwd=REPO,
        check=False,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def test_installer_exists_and_is_executable() -> None:
    assert SCRIPT.is_file()
    assert SCRIPT.read_text(encoding="utf-8").startswith("#!/usr/bin/env bash")


def test_help_documents_the_supported_path() -> None:
    result = _run("--help")
    assert result.returncode == 0
    assert "install.sh" in result.stdout
    assert "--check" in result.stdout


def test_check_mode_passes_when_simulated() -> None:
    result = _run("--check", "--simulate")
    assert result.returncode == 0, result.stderr
    assert "prerequisites satisfied" in result.stdout


def test_dry_run_creates_nothing(tmp_path: Path) -> None:
    prefix = tmp_path / "prefix"
    result = _run("--dry-run", "--simulate", "--prefix", str(prefix))
    assert result.returncode == 0, result.stderr
    assert "would create a virtualenv" in result.stdout
    # The dry run must not advertise an install the real path does not do.
    assert "requirements-piper.txt" not in result.stdout
    assert not prefix.exists()


def test_prefix_flag_controls_the_venv_path(tmp_path: Path) -> None:
    """Regression: --prefix used to be parsed after the venv path was fixed."""
    prefix = tmp_path / "custom"
    result = _run("--dry-run", "--simulate", "--prefix", str(prefix))
    assert f"{prefix}/lib/aivoice/venv" in result.stdout
    assert str(Path.home() / ".local" / "lib" / "aivoice") not in result.stdout


def test_explicit_venv_still_wins(tmp_path: Path) -> None:
    venv = tmp_path / "venv"
    result = _run(
        "--dry-run", "--simulate", "--prefix", str(tmp_path / "p"), "--venv", str(venv)
    )
    assert result.returncode == 0, result.stderr
    assert str(venv) in result.stdout


def test_missing_prerequisites_print_exact_remediation() -> None:
    result = _run("--check")
    output = result.stdout + result.stderr
    if result.returncode == 0:
        # A full desktop install: nothing to remediate.
        assert "prerequisites satisfied" in result.stdout
        return
    assert result.returncode == 2
    assert "install them first" in output
    assert ("apt" in output) or ("dnf" in output) or ("pacman" in output)


def test_plain_run_with_missing_prereqs_exits_2(tmp_path: Path) -> None:
    """Docs promise exit 2 (not 1) when prerequisites are missing."""
    if _run("--check").returncode == 0:
        return  # a full desktop install: nothing to remediate
    prefix = tmp_path / "never-created"
    result = _run("--prefix", str(prefix))
    assert result.returncode == 2, result.stderr
    assert "install them first" in (result.stdout + result.stderr)
    assert not prefix.exists()


def test_uninstall_removes_only_what_the_installer_created(tmp_path: Path) -> None:
    prefix = tmp_path / "prefix"
    (prefix / "bin").mkdir(parents=True)
    (prefix / "bin" / "aivoice").write_text("#!/bin/sh\n")
    (prefix / "share" / "aivoice").mkdir(parents=True)
    (prefix / "share" / "aivoice" / "install.json").write_text("{}")
    (prefix / "lib" / "aivoice" / "venv" / "bin").mkdir(parents=True)
    data_root = prefix / "data"
    data_root.mkdir()
    (data_root / "keep.yaml").write_text("x")

    result = _run("--uninstall", "--prefix", str(prefix))

    assert result.returncode == 0, result.stderr
    assert not (prefix / "bin" / "aivoice").exists()
    assert not (prefix / "share" / "aivoice").exists()
    assert not (prefix / "lib" / "aivoice" / "venv").exists()
    assert (data_root / "keep.yaml").exists(), "uninstall must not delete user data"


def test_uninstall_is_idempotent(tmp_path: Path) -> None:
    prefix = tmp_path / "empty"
    result = _run("--uninstall", "--prefix", str(prefix))
    assert result.returncode == 0, result.stderr
    assert "nothing to uninstall" in result.stdout


def test_uninstall_ignores_missing_prerequisites(tmp_path: Path) -> None:
    """Removing an install must work on a machine that no longer has the prereqs."""
    if _run("--check").returncode == 0:
        return
    prefix = tmp_path / "p"
    (prefix / "bin").mkdir(parents=True)
    (prefix / "bin" / "aivoice").write_text("x")
    result = _run("--uninstall", "--prefix", str(prefix))
    assert result.returncode == 0, result.stderr
    assert not (prefix / "bin" / "aivoice").exists()


def test_mit_license_mode_avoids_the_gpl_engine(tmp_path: Path) -> None:
    result = _run(
        "--dry-run", "--simulate", "--license-mode", "mit", "--prefix", str(tmp_path / "p")
    )
    assert result.returncode == 0, result.stderr
    assert "requirements-core.lock" in result.stdout
    assert "Piper engine" in result.stdout


def test_gpl_license_mode_installs_the_pinned_engine(tmp_path: Path) -> None:
    result = _run(
        "--dry-run", "--simulate", "--license-mode", "gpl", "--prefix", str(tmp_path / "p")
    )
    assert result.returncode == 0, result.stderr
    assert "requirements.lock" in result.stdout
    assert "includes the pinned Piper engine" in result.stdout


def test_unknown_license_mode_is_rejected() -> None:
    result = _run("--license-mode", "proprietary")
    assert result.returncode == 2
    assert "--license-mode" in result.stderr


def test_unknown_option_is_rejected() -> None:
    result = _run("--definitely-not-an-option")
    assert result.returncode == 2
    assert "unknown option" in result.stderr
