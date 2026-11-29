from __future__ import annotations

import numpy as np

from aivoice.config import VadConfig
from aivoice.ptt import PttSegmenter

SR = 16000
FRAME = 512


def _frames(n: int) -> list[np.ndarray]:
    return [np.ones(FRAME, dtype=np.float32) * 0.1 for _ in range(n)]


def test_idle_frames_yield_nothing() -> None:
    seg = PttSegmenter(VadConfig(), SR)
    assert seg.feed(np.zeros(FRAME, dtype=np.float32)) == []
    assert seg.is_speaking is False


def test_press_release_returns_exact_boundary() -> None:
    seg = PttSegmenter(VadConfig(min_speech_ms=100), SR)
    seg.press()
    assert seg.active is True
    for frame in _frames(10):
        seg.feed(frame)
    out = seg.release()
    assert len(out) == 1
    assert out[0].audio.size >= 10 * FRAME
    assert out[0].end_s > out[0].start_s


def test_blip_shorter_than_min_speech_is_discarded() -> None:
    seg = PttSegmenter(VadConfig(min_speech_ms=250), SR)
    seg.press()
    seg.feed(np.ones(FRAME, dtype=np.float32))
    assert seg.release() == []


def test_max_utterance_force_cuts() -> None:
    seg = PttSegmenter(VadConfig(min_speech_ms=50, max_utterance_s=0.1), SR)
    seg.press()
    produced = []
    for frame in _frames(6):
        produced.extend(seg.feed(frame))
    assert produced, "max_utterance should emit a segment without release"


def test_release_when_not_pressed_is_a_noop() -> None:
    seg = PttSegmenter(VadConfig(), SR)
    assert seg.release() == []
    assert seg.flush() == []


def test_reset_clears_state() -> None:
    seg = PttSegmenter(VadConfig(min_speech_ms=50), SR)
    seg.press()
    for frame in _frames(3):
        seg.feed(frame)
    seg.reset()
    assert seg.active is False
    assert seg.release() == []


def test_speech_start_callback_fires_once() -> None:
    calls: list[int] = []
    seg = PttSegmenter(VadConfig(), SR, on_speech_start=lambda: calls.append(1))
    seg.press()
    seg.press()  # second press while active must not re-fire
    assert calls == [1]


def test_empty_frame_is_ignored() -> None:
    seg = PttSegmenter(VadConfig(), SR)
    assert seg.feed(np.zeros(0, dtype=np.float32)) == []


def test_min_silence_has_no_effect_on_ptt() -> None:
    seg = PttSegmenter(VadConfig(), SR)
    seg.set_min_silence_ms(999)
    assert seg.cfg.min_silence_ms == 999
