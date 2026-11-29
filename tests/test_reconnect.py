"""Audio open retry: a device that is still coming up must not fail the run."""

from __future__ import annotations

import pytest

from aivoice.audio.reconnect import open_with_retry


def test_retries_until_the_device_opens():
    calls = []

    def factory():
        calls.append(1)
        if len(calls) < 3:
            raise OSError("device busy")
        return "stream"

    assert open_with_retry(factory, sleep=lambda _s: None) == "stream"
    assert len(calls) == 3


def test_reraises_the_last_error_after_the_budget():
    def factory():
        raise OSError("no such device")

    with pytest.raises(OSError, match="no such device"):
        open_with_retry(factory, attempts=2, sleep=lambda _s: None)


def test_backoff_grows_and_attempts_is_at_least_one():
    waits: list[float] = []

    def factory():
        raise OSError("nope")

    with pytest.raises(OSError):
        open_with_retry(factory, attempts=0, backoff_s=0.5, sleep=waits.append)
    assert len(waits) == 0  # attempts=0 still means one try

    with pytest.raises(OSError):
        open_with_retry(factory, attempts=3, backoff_s=0.5, sleep=waits.append)
    assert waits == [0.5, 1.0]


def test_success_first_time_does_not_sleep():
    assert open_with_retry(lambda: 1, sleep=lambda _s: pytest.fail("slept")) == 1
