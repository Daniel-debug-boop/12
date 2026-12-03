"""Audio device recovery: mid-session stream failure and transparent reopen.

These tests mock sounddevice so no real audio hardware is required.  The
callback is exercised directly to simulate status errors from a dying device,
then :meth:`recover` is called to verify a fresh stream is opened.
"""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import pytest

from aivoice.audio.io import AudioCapture, AudioPlayer, open_player
from aivoice.audio.reconnect import open_with_retry
from aivoice.config import AudioConfig, Config, RecoveryConfig
from aivoice.errors import AudioDeviceError, AudioRecoveryError, ConfigError
from aivoice.pipeline import Pipeline

# --------------------------------------------------------------------------- #
# RecoveryConfig
# --------------------------------------------------------------------------- #

def test_recovery_config_defaults():
    r = RecoveryConfig()
    assert r.enabled is True
    assert r.max_consecutive_errors == 5
    assert r.recovery_attempts == 5
    assert r.recovery_backoff_s == 1.0
    assert r.recovery_max_backoff_s == 30.0
    assert r.recovery_max_cycles == 3
    assert r.health_check_interval_s == 1.0


def test_config_includes_recovery():
    c = Config()
    assert isinstance(c.recovery, RecoveryConfig)


def test_recovery_config_validation():
    c = Config(recovery=RecoveryConfig(max_consecutive_errors=0))
    with pytest.raises(ConfigError):
        c.validate()
    c = Config(recovery=RecoveryConfig(recovery_attempts=0))
    with pytest.raises(ConfigError):
        c.validate()
    c = Config(recovery=RecoveryConfig(recovery_backoff_s=0.0))
    with pytest.raises(ConfigError):
        c.validate()
    c = Config(recovery=RecoveryConfig(recovery_max_cycles=0))
    with pytest.raises(ConfigError):
        c.validate()
    c = Config(recovery=RecoveryConfig(health_check_interval_s=0.1))
    with pytest.raises(ConfigError):
        c.validate()


# --------------------------------------------------------------------------- #
# Fake sounddevice stream
# --------------------------------------------------------------------------- #

class _FakeStream:
    """Minimal stand-in for sd.InputStream / sd.OutputStream."""

    def __init__(self, *, fail_on_start: bool = False):
        self.fail_on_start = fail_on_start
        self.started = False
        self.stopped = False
        self.closed = False

    def start(self):
        if self.fail_on_start:
            raise OSError("simulated start failure")
        self.started = True

    def stop(self):
        self.stopped = True

    def close(self):
        self.closed = True


def _make_sd(*, capture_fail_open: bool = False, player_fail_open: bool = False,
             capture_fail_start: bool = False, player_fail_start: bool = False):
    """Return a fake sounddevice module plus the streams it created."""
    streams = []

    def query_devices(*a, **k):
        return [
            {"name": "default", "max_input_channels": 2, "max_output_channels": 2,
             "default_samplerate": 16000},
            {"name": "AI_Virtual_Mic", "max_input_channels": 0, "max_output_channels": 2,
             "default_samplerate": 24000},
        ]

    def default_device(kind=None):
        return (0, 1)

    def check_input_settings(*a, **k):
        pass

    def check_output_settings(*a, **k):
        pass

    def InputStream(*a, **k):
        s = _FakeStream(fail_on_start=capture_fail_open or capture_fail_start)
        streams.append(("input", s))
        return s

    def OutputStream(*a, **k):
        s = _FakeStream(fail_on_start=player_fail_open or player_fail_start)
        streams.append(("output", s))
        return s

    return SimpleNamespace(
        query_devices=query_devices,
        default_device=default_device,
        check_input_settings=check_input_settings,
        check_output_settings=check_output_settings,
        InputStream=InputStream,
        OutputStream=OutputStream,
    ), streams


# --------------------------------------------------------------------------- #
# AudioCapture recovery
# --------------------------------------------------------------------------- #

def _capture_with_sd(monkeypatch, *, fail_open: bool = False, fail_start: bool = False):
    sd, streams = _make_sd(capture_fail_open=fail_open, capture_fail_start=fail_start)
    monkeypatch.setattr("aivoice.audio.io._sd", lambda: sd)
    cfg = AudioConfig(capture_rate=16000, block_ms=32)
    received = []
    cap = AudioCapture(cfg, received.append, device=None, recovery=RecoveryConfig(
        max_consecutive_errors=2,
        recovery_attempts=2,
        recovery_backoff_s=0.01,
        recovery_max_backoff_s=0.05,
        recovery_max_cycles=2,
        health_check_interval_s=0.01,
    ))
    return cap, streams, received


def test_capture_healthy_after_start(monkeypatch):
    cap, _streams, _received = _capture_with_sd(monkeypatch)
    cap.start()
    assert cap.is_healthy() is True
    cap.stop()


def test_capture_unhealthy_after_consecutive_errors(monkeypatch):
    cap, _streams, _received = _capture_with_sd(monkeypatch)
    cap.start()
    assert cap.is_healthy() is True
    for _ in range(3):
        cap._record_callback_error()
    assert cap.is_healthy() is False
    cap.stop()


def test_capture_recover_reopens_stream(monkeypatch):
    cap, streams, _received = _capture_with_sd(monkeypatch)
    cap.start()
    first_stream = streams[0][1]
    assert first_stream.started is True
    assert cap.is_healthy() is True

    cap._healthy = False
    cap._consecutive_errors = 10
    cap.recover()
    assert cap.is_healthy() is True
    assert len(streams) == 2  # original + replacement
    assert streams[1][1].started is True
    assert first_stream.stopped is True
    assert first_stream.closed is True
    cap.stop()


def test_capture_recovery_exhausted(monkeypatch):
    cap, _streams, _received = _capture_with_sd(monkeypatch, fail_open=True)
    with pytest.raises(AudioDeviceError):
        cap.start()  # initial open fails -> AudioDeviceError
    cap._healthy = False
    cap._consecutive_errors = 10
    with pytest.raises(AudioRecoveryError):
        cap.recover()


def test_capture_stop_is_idempotent(monkeypatch):
    cap, _streams, _received = _capture_with_sd(monkeypatch)
    cap.start()
    cap.stop()
    cap.stop()
    cap.stop()
    assert cap.stream is None


# --------------------------------------------------------------------------- #
# AudioPlayer recovery
# --------------------------------------------------------------------------- #

def _player_with_sd(monkeypatch, *, fail_open: bool = False, fail_start: bool = False):
    sd, streams = _make_sd(player_fail_open=fail_open, player_fail_start=fail_start)
    monkeypatch.setattr("aivoice.audio.io._sd", lambda: sd)
    cfg = AudioConfig(output_volume=1.0)
    player = AudioPlayer(cfg, device=None, recovery=RecoveryConfig(
        max_consecutive_errors=2,
        recovery_attempts=2,
        recovery_backoff_s=0.01,
        recovery_max_backoff_s=0.05,
        recovery_max_cycles=2,
        health_check_interval_s=0.01,
    ))
    return player, streams


def test_player_healthy_after_start(monkeypatch):
    player, _streams = _player_with_sd(monkeypatch)
    player.start()
    assert player.is_healthy() is True
    player.close()


def test_player_unhealthy_after_consecutive_errors(monkeypatch):
    player, _streams = _player_with_sd(monkeypatch)
    player.start()
    assert player.is_healthy() is True
    for _ in range(3):
        player._record_callback_error()
    assert player.is_healthy() is False
    player.close()


def test_player_recover_reopens_stream(monkeypatch):
    player, streams = _player_with_sd(monkeypatch)
    player.start()
    first_stream = streams[0][1]
    player._healthy = False
    player._consecutive_errors = 10
    player.recover()
    assert player.is_healthy() is True
    assert len(streams) == 2
    assert streams[1][1].started is True
    assert first_stream.stopped is True
    assert first_stream.closed is True
    player.close()


def test_player_recovery_exhausted(monkeypatch):
    player, _streams = _player_with_sd(monkeypatch, fail_open=True)
    with pytest.raises(AudioDeviceError):
        player.start()
    player._healthy = False
    player._consecutive_errors = 10
    with pytest.raises(AudioRecoveryError):
        player.recover()


# --------------------------------------------------------------------------- #
# open_player passes recovery through
# --------------------------------------------------------------------------- #

def test_open_player_passes_recovery(monkeypatch):
    sd, _streams = _make_sd()
    monkeypatch.setattr("aivoice.audio.io._sd", lambda: sd)
    cfg = AudioConfig()
    rec = RecoveryConfig(max_consecutive_errors=3)
    player = open_player(cfg, recovery=rec)
    assert player._recovery.max_consecutive_errors == 3
    player.close()


# --------------------------------------------------------------------------- #
# open_with_retry still works (no regression)
# --------------------------------------------------------------------------- #

def test_open_with_retry_retries_then_succeeds():
    calls = {"n": 0}

    def factory():
        calls["n"] += 1
        if calls["n"] < 3:
            raise OSError("transient")
        return "ok"

    result = open_with_retry(factory, attempts=3, backoff_s=0.01, sleep=lambda _: None)
    assert result == "ok"
    assert calls["n"] == 3


def test_open_with_retry_raises_last_error():
    def factory():
        raise OSError("permanent")

    with pytest.raises(OSError, match="permanent"):
        open_with_retry(factory, attempts=2, backoff_s=0.01, sleep=lambda _: None)


# --------------------------------------------------------------------------- #
# Point 4: simultaneous capture + playback failure recovery
# --------------------------------------------------------------------------- #

def test_simultaneous_capture_playback_recovery(monkeypatch):
    """Both capture and playback streams fail; each recovers independently."""
    # Build one sd where both input and output fail on open.
    def query_devices(*a, **k):
        return [
            {"name": "default", "max_input_channels": 2, "max_output_channels": 2,
             "default_samplerate": 16000},
            {"name": "AI_Virtual_Mic", "max_input_channels": 0, "max_output_channels": 2,
             "default_samplerate": 24000},
        ]

    streams = []

    def default_device(kind=None):
        return (0, 1)

    def check_input_settings(*a, **k):
        pass

    def check_output_settings(*a, **k):
        pass

    def InputStream(*a, **k):
        s = _FakeStream(fail_on_start=True)
        streams.append(("input", s))
        return s

    def OutputStream(*a, **k):
        s = _FakeStream(fail_on_start=True)
        streams.append(("output", s))
        return s

    sd = SimpleNamespace(
        query_devices=query_devices,
        default_device=default_device,
        check_input_settings=check_input_settings,
        check_output_settings=check_output_settings,
        InputStream=InputStream,
        OutputStream=OutputStream,
    )
    monkeypatch.setattr("aivoice.audio.io._sd", lambda: sd)

    cfg = AudioConfig(capture_rate=16000, block_ms=32)
    rec = RecoveryConfig(
        max_consecutive_errors=2,
        recovery_attempts=2,
        recovery_backoff_s=0.01,
        recovery_max_backoff_s=0.05,
        recovery_max_cycles=2,
        health_check_interval_s=0.01,
    )

    # Capture fails to open.
    cap = AudioCapture(cfg, lambda f: None, device=None, recovery=rec)
    with pytest.raises(AudioDeviceError):
        cap.start()

    # Playback fails to open.
    ply = AudioPlayer(cfg, device=None, recovery=rec)
    with pytest.raises(AudioDeviceError):
        ply.start()

    # Now mark both unhealthy and recover: streams must be reopened.
    cap._healthy = False
    cap._consecutive_errors = 10
    # Make the fake sd succeed on recovery (flip fail flags).
    fail_on_start_capture = [False]

    def InputStream2(*a, **k):
        s = _FakeStream(fail_on_start=fail_on_start_capture[0])
        streams.append(("input", s))
        return s

    sd.InputStream = InputStream2
    fail_on_start_capture[0] = False
    cap.recover()
    assert cap.is_healthy() is True

    fail_on_start_playback = [False]

    def OutputStream2(*a, **k):
        s = _FakeStream(fail_on_start=fail_on_start_playback[0])
        streams.append(("output", s))
        return s

    sd.OutputStream = OutputStream2
    fail_on_start_playback[0] = False
    ply.recover()
    assert ply.is_healthy() is True

    cap.stop()
    ply.close()


# --------------------------------------------------------------------------- #
# Point 5: watchdog shutdown, restart, recovery exhaustion behavior
# --------------------------------------------------------------------------- #

class _FakeHealthyStream:
    def __init__(self, healthy: bool = True):
        self.healthy = healthy
        self.recovered = False
        self.closed = False

    def is_healthy(self) -> bool:
        return self.healthy

    def recover(self) -> None:
        self.recovered = True
        self.healthy = True

    def stop(self) -> None:
        self.closed = True


def _make_pipe_with_health(capture_healthy: bool, player_healthy: bool) -> Pipeline:
    cfg = Config(recovery=RecoveryConfig(health_check_interval_s=0.01))
    pipe = Pipeline(cfg)
    pipe.capture = _FakeHealthyStream(capture_healthy)
    pipe.player = _FakeHealthyStream(player_healthy)
    pipe._fatal = None
    return pipe


def test_watchdog_recovers_unhealthy_capture(monkeypatch):
    pipe = _make_pipe_with_health(capture_healthy=False, player_healthy=True)
    cap = pipe.capture
    assert isinstance(cap, _FakeHealthyStream)
    # Run one iteration of the health worker manually.
    pipe._stop.clear()
    pipe._check_health_once()
    assert cap.recovered is True
    assert cap.healthy is True
    assert pipe._fatal is None


def test_watchdog_recovers_unhealthy_playback(monkeypatch):
    pipe = _make_pipe_with_health(capture_healthy=True, player_healthy=False)
    ply = pipe.player
    assert isinstance(ply, _FakeHealthyStream)
    pipe._stop.clear()
    pipe._check_health_once()
    assert ply.recovered is True
    assert ply.healthy is True
    assert pipe._fatal is None


def test_watchdog_no_action_when_both_healthy(monkeypatch):
    pipe = _make_pipe_with_health(capture_healthy=True, player_healthy=True)
    pipe._stop.clear()
    pipe._check_health_once()
    assert pipe.capture.recovered is False
    assert pipe.player.recovered is False
    assert pipe._fatal is None


def test_watchdog_sets_fatal_when_capture_recovery_exhausted(monkeypatch):
    pipe = _make_pipe_with_health(capture_healthy=False, player_healthy=True)
    cap = pipe.capture

    def failing_recover():
        cap.recovered = True
        cap.healthy = False  # still unhealthy after recovery
        raise AudioRecoveryError("exhausted")

    cap.recover = failing_recover  # type: ignore[method-assign]
    pipe._stop.clear()
    pipe._check_health_once()
    assert pipe._fatal is not None
    assert "exhausted" in pipe._fatal


def test_watchdog_stops_when_stop_set(monkeypatch):
    pipe = _make_pipe_with_health(capture_healthy=False, player_healthy=True)
    pipe._stop.set()
    # Should return immediately without attempting recovery.
    pipe._check_health_once()
    assert pipe.capture.recovered is False
    assert pipe._fatal is None


def test_run_forever_raises_fatal_after_recovery_exhaustion(monkeypatch):
    pipe = _make_pipe_with_health(capture_healthy=False, player_healthy=True)
    cap = pipe.capture

    def failing_recover():
        cap.healthy = False
        raise AudioRecoveryError("exhausted")

    cap.recover = failing_recover  # type: ignore[method-assign]
    pipe._stop.clear()
    pipe._check_health_once()
    assert pipe._fatal == "exhausted"


# --------------------------------------------------------------------------- #
# Repeated failures, simultaneous failure, deadlocks and passthrough recovery
# --------------------------------------------------------------------------- #

def test_capture_recover_survives_repeated_open_failures(monkeypatch):
    """The first reopen attempts fail; a later attempt still brings it back."""
    sd, streams = _make_sd()
    monkeypatch.setattr("aivoice.audio.io._sd", lambda: sd)
    calls = {"n": 0}

    def flaky_stream(*a, **k):
        calls["n"] += 1
        stream = _FakeStream(fail_on_start=calls["n"] <= 2)
        streams.append(("input", stream))
        return stream

    sd.InputStream = flaky_stream
    cap = AudioCapture(
        AudioConfig(capture_rate=16000, block_ms=32),
        lambda frame: None,
        device=None,
        recovery=RecoveryConfig(
            max_consecutive_errors=2,
            recovery_attempts=3,
            recovery_backoff_s=0.01,
            recovery_max_backoff_s=0.05,
            recovery_max_cycles=2,
            health_check_interval_s=0.01,
        ),
    ).start()
    for _ in range(3):
        cap._record_callback_error()
    assert cap.is_healthy() is False

    cap.recover()

    assert calls["n"] == 4  # original + two failed reopens + one that worked
    assert cap.is_healthy() is True
    assert streams[-1][1].started is True
    cap.stop()


def test_capture_recover_raises_after_every_reopen_fails(monkeypatch):
    cap, _streams, _received = _capture_with_sd(monkeypatch)
    cap.start()
    sd, streams = _make_sd()

    def always_fail(*a, **k):
        stream = _FakeStream(fail_on_start=True)
        streams.append(("input", stream))
        return stream

    sd.InputStream = always_fail
    monkeypatch.setattr("aivoice.audio.io._sd", lambda: sd)
    cap._healthy = False
    cap._consecutive_errors = 10

    with pytest.raises(AudioRecoveryError):
        cap.recover()

    assert len(streams) >= 2  # the reopen attempts are really tried
    assert all(stream.fail_on_start for _kind, stream in streams)
    cap.stop()


def test_watchdog_recovers_simultaneous_capture_and_playback():
    pipe = _make_pipe_with_health(capture_healthy=False, player_healthy=False)
    pipe._stop.clear()

    pipe._check_health_once()

    assert pipe.capture.recovered is True
    assert pipe.player.recovered is True
    assert pipe._fatal is None
    counters = pipe.metrics.counters()
    assert counters["capture_recovery"] == 1
    assert counters["playback_recovery"] == 1


def test_watchdog_shutdown_during_recovery_is_bounded():
    """Stopping mid-recovery must not deadlock: the worker exits and is seen."""
    pipe = _make_pipe_with_health(capture_healthy=False, player_healthy=True)
    cap = pipe.capture
    entered = threading.Event()
    release = threading.Event()

    def slow_recover():
        entered.set()
        release.wait(timeout=5.0)
        cap.recovered = True
        cap.healthy = True

    cap.recover = slow_recover  # type: ignore[method-assign]
    worker = threading.Thread(target=pipe._health_worker, daemon=True)
    worker.start()
    assert entered.wait(timeout=5.0)

    pipe._stop.set()
    release.set()
    worker.join(timeout=5.0)

    assert not worker.is_alive()
    assert pipe._health_done.is_set()


def test_pipeline_stop_is_bounded_while_recovery_runs():
    pipe = _make_pipe_with_health(capture_healthy=False, player_healthy=True)
    cap = pipe.capture
    entered = threading.Event()
    release = threading.Event()

    def slow_recover():
        entered.set()
        release.wait(timeout=5.0)
        cap.recovered = True
        cap.healthy = True

    cap.recover = slow_recover  # type: ignore[method-assign]
    pipe.player.close = lambda: None  # type: ignore[method-assign]
    worker = threading.Thread(target=pipe._health_worker, daemon=True)
    worker.start()
    pipe._threads.append(worker)
    assert entered.wait(timeout=5.0)
    threading.Timer(0.2, release.set).start()

    started = time.perf_counter()
    pipe.stop()
    elapsed = time.perf_counter() - started

    assert not worker.is_alive()
    assert elapsed < 3.0
    assert pipe._health_done.is_set()


class _FakeCaptureDevice:
    def __init__(self, cfg, on_frame, device=None, recovery=None):
        self.on_frame = on_frame

    def start(self):
        return self

    def stop(self):
        return None

    def is_healthy(self):
        return True


class _FakePlayerDevice:
    def play(self, frame, rate):
        return None

    def close(self):
        return None


def _passthrough_pipe(monkeypatch, *, recovery_enabled: bool) -> Pipeline:
    import aivoice.pipeline as pipeline_module

    monkeypatch.setattr(pipeline_module, "AudioCapture", _FakeCaptureDevice)
    monkeypatch.setattr(
        pipeline_module, "open_player", lambda *a, **k: _FakePlayerDevice()
    )
    cfg = Config()
    cfg.runtime.mode = "passthrough"
    cfg.recovery.enabled = recovery_enabled
    return Pipeline(cfg)


def test_passthrough_mode_runs_the_health_watchdog(monkeypatch):
    pipe = _passthrough_pipe(monkeypatch, recovery_enabled=True)

    pipe.start()

    assert any(th.name == "aivoice-health" for th in pipe._threads)
    pipe.stop()
    assert pipe._health_done.is_set()
    assert not any(th.is_alive() for th in pipe._threads)


def test_passthrough_mode_skips_the_watchdog_when_recovery_is_off(monkeypatch):
    pipe = _passthrough_pipe(monkeypatch, recovery_enabled=False)

    pipe.start()

    assert not any(th.name == "aivoice-health" for th in pipe._threads)
    pipe.stop()
