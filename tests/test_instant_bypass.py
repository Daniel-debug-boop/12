"""Instant bypass: the raw microphone must reach the output, with no stale AI."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from aivoice.config import Config
from aivoice.pipeline import Pipeline
from aivoice.ptt import PttSocket, send_command


class _FakePlayer:
    def __init__(self) -> None:
        self.plays: list[tuple[np.ndarray, int]] = []
        self.flushes = 0
        self.playing = True

    def play(self, audio, sample_rate: int, *, stop_first: bool = False) -> None:
        self.plays.append((np.asarray(audio, dtype=np.float32), sample_rate))

    def flush(self) -> None:
        self.flushes += 1
        self.playing = False

    def close(self) -> None:
        self.playing = False


def test_bypass_sends_raw_frames_and_flushes_stale_audio() -> None:
    cfg = Config()
    cfg.llm.enabled = False
    pipe = Pipeline(cfg)
    pipe.prepare = lambda *a, **k: pipe  # type: ignore[method-assign]
    player = _FakePlayer()
    pipe.player = player

    frame = np.zeros(512, dtype=np.float32)
    pipe.feed_frame(frame)
    assert pipe._frame_q.qsize() == 1, "the normal path must queue frames for the VAD"

    pipe.enable_bypass()
    assert pipe.bypass_active is True
    assert player.flushes == 1, "the stale AI reply was not flushed"
    assert pipe._frame_q.qsize() == 0, "a queued pre-bypass frame survived"

    raw = (np.sin(np.arange(512) / 20.0) * 0.1).astype(np.float32)
    pipe.feed_frame(raw)
    assert len(player.plays) == 1, "the raw frame did not reach the output"
    played, rate = player.plays[0]
    assert np.array_equal(played, raw)
    assert rate == cfg.audio.capture_rate
    assert pipe._frame_q.qsize() == 0, "raw audio leaked into the VAD/STT path"

    pipe.disable_bypass()
    assert pipe.bypass_active is False
    pipe.feed_frame(frame)
    assert len(player.plays) == 1, "a frame played while bypass was already released"
    assert pipe._frame_q.qsize() == 1, "the AI path did not resume"


def test_bypass_socket_controls_the_bypass(tmp_path: Path) -> None:
    path = tmp_path / "bypass.sock"
    state = {"on": False}

    def down() -> None:
        state["on"] = True

    def up() -> None:
        state["on"] = False

    def wait_for(value: bool) -> None:
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and state["on"] is not value:
            time.sleep(0.02)
        assert state["on"] is value

    server = PttSocket(path, down, up, label="bypass").start()
    try:
        send_command(path, "down")
        wait_for(True)
        send_command(path, "up")
        wait_for(False)
        send_command(path, "toggle")
        wait_for(True)
    finally:
        server.close()


def test_stop_reports_the_bypass_release() -> None:
    cfg = Config()
    cfg.llm.enabled = False
    pipe = Pipeline(cfg)
    pipe.prepare = lambda *a, **k: pipe  # type: ignore[method-assign]
    pipe.player = _FakePlayer()

    class _Capture:
        def start(self):
            return self

        def stop(self) -> None:
            return None

    pipe.capture = _Capture()
    pipe.enable_bypass()
    pipe.stop()
    assert pipe.bypass_active is False
    assert pipe.metrics.counters().get("bypass_released", 0) >= 1
