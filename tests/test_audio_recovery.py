"""Audio device recovery: mid-session stream failure and transparent reopen.

These tests mock sounddevice so no real audio hardware is required.  The
callback is exercised directly to simulate status errors from a dying device,
then :meth:`recover` is called to verify a fresh stream is opened.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from aivoice.audio.io import AudioCapture, AudioPlayer, open_player
from aivoice.audio.reconnect import open_with_retry
from aivoice.config import AudioConfig, Config, RecoveryConfig
from aivoice.errors import AudioDeviceError, AudioRecoveryError, ConfigError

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
