"""One live pipeline per data root.

Two `aivoice run` processes publish into the same virtual microphone and write
the same log file. The audible result is garbled audio, which reads as "the
product is broken" rather than "you started it twice", so the second process
refuses to start instead.

The lock is an advisory ``flock`` on a small file under the data root. The
kernel drops it when the process dies, so a crashed run never leaves a stale
lock that needs manual cleanup.
"""

from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any

if sys.version_info >= (3, 11):
    from typing import Self
else:  # pragma: no cover - Python 3.10
    from typing_extensions import Self

from .config import PROJECT_ROOT
from .errors import AIVoiceError

LOCK_NAME = "aivoice.lock"


class AlreadyRunningError(AIVoiceError):
    """Another live pipeline already owns this data root."""


@dataclass
class InstanceLock:
    path: Path
    handle: IO[Any] | None = None

    def release(self) -> None:
        handle, self.handle = self.handle, None
        if handle is None:
            return
        try:
            _unlock(handle)
        finally:
            handle.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.release()


def lock_path(root: str | Path | None = None) -> Path:
    base = Path(root).expanduser() if root else PROJECT_ROOT
    return base / "run" / LOCK_NAME


def _unlock(handle: IO[Any]) -> None:
    try:
        import fcntl
    except ImportError:  # pragma: no cover - Windows
        return
    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _read_owner(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8").strip() or "another process"
    except OSError:  # pragma: no cover - raced with the writer
        return "another process"


def acquire(root: str | Path | None = None) -> InstanceLock:
    """Take the single-instance lock or raise :class:`AlreadyRunningError`."""
    path = lock_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a+", encoding="utf-8")
    try:
        import fcntl
    except ImportError:  # pragma: no cover - Windows: best-effort, no advisory lock
        handle.close()
        return InstanceLock(path)

    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        owner = _read_owner(path)
        handle.close()
        raise AlreadyRunningError(
            "AIVoice is already running against this data root",
            hint=(
                f"stop the other process ({owner}), or use a separate instance with "
                "AIVOICE_ROOT=/some/other/dir aivoice run"
            ),
        ) from None

    handle.seek(0)
    handle.truncate()
    handle.write(f"pid={os.getpid()} started={time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n")
    handle.flush()
    return InstanceLock(path, handle)


def is_running(root: str | Path | None = None) -> bool:
    """True when another process currently holds the lock."""
    path = lock_path(root)
    if not path.exists():
        return False
    try:
        import fcntl
    except ImportError:  # pragma: no cover - Windows
        return False
    with path.open("a+", encoding="utf-8") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return True
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    return False


__all__ = ["AlreadyRunningError", "InstanceLock", "acquire", "is_running", "lock_path"]
