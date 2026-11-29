"""Single-instance guard: two live pipelines must not share a data root."""

from __future__ import annotations

from pathlib import Path

import pytest

from aivoice import cli, lock
from aivoice.lock import AlreadyRunningError, acquire, is_running, lock_path


def test_acquire_and_release(tmp_path: Path):
    lk = acquire(tmp_path)
    assert lock_path(tmp_path).exists()
    assert "pid=" in lock_path(tmp_path).read_text(encoding="utf-8")
    assert is_running(tmp_path) is True
    lk.release()
    assert is_running(tmp_path) is False


def test_second_instance_is_refused_with_the_owner(tmp_path: Path):
    first = acquire(tmp_path)
    try:
        with pytest.raises(AlreadyRunningError) as excinfo:
            acquire(tmp_path)
        assert "already running" in str(excinfo.value)
        assert "AIVOICE_ROOT" in (excinfo.value.hint or "")
    finally:
        first.release()


def test_lock_is_reusable_after_release(tmp_path: Path):
    acquire(tmp_path).release()
    second = acquire(tmp_path)
    second.release()


def test_context_manager_releases(tmp_path: Path):
    with acquire(tmp_path):
        assert is_running(tmp_path)
    assert not is_running(tmp_path)


def test_run_refuses_a_second_instance(tmp_path: Path, monkeypatch, capsys):
    monkeypatch.setattr(lock, "lock_path", lambda root=None: tmp_path / "run" / "aivoice.lock")
    holder = acquire(tmp_path)
    try:
        rc = cli.main(["run", "--quiet"])
    finally:
        holder.release()
    assert rc == 1
    assert "already running" in capsys.readouterr().err
