"""Opening an audio device that is not ready yet.

The most common first-run failure is not a missing device: it is PulseAudio,
PipeWire or a USB interface that is still coming up, so PortAudio refuses the
stream once and succeeds a moment later. The same happens when a headset is
unplugged and replugged between calls.

`open_with_retry` keeps that policy in one tested place instead of ad-hoc sleeps
around every `InputStream`. It retries only the *open*, never the audio callback,
so a device that disappears mid-call still surfaces as a real error rather than
silently dropping speech.

Known limitation: a stream that dies mid-run is not transparently reopened (that
needs a device test rig to validate); the operator restarts the run and the lock
file makes that safe.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import TypeVar

log = logging.getLogger(__name__)

T = TypeVar("T")


def open_with_retry(
    factory: Callable[[], T],
    *,
    attempts: int = 3,
    backoff_s: float = 0.4,
    sleep: Callable[[float], None] = time.sleep,
    label: str = "audio device",
) -> T:
    """Call `factory` until it succeeds; re-raise the last error after `attempts`."""
    attempts = max(1, attempts)
    last: BaseException | None = None
    for attempt in range(1, attempts + 1):
        try:
            return factory()
        except Exception as exc:  # noqa: BLE001 - PortAudio raises its own types
            last = exc
            if attempt < attempts:
                log.warning(
                    "%s open failed (attempt %d/%d): %s; retrying", label, attempt, attempts, exc
                )
                sleep(backoff_s * attempt)
    assert last is not None
    raise last


__all__ = ["open_with_retry"]
