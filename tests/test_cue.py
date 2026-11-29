from __future__ import annotations

import sys

from aivoice.cue import Cue


class _FakeStderr:
    def __init__(self) -> None:
        self.chunks: list[str] = []

    def isatty(self) -> bool:
        return True

    def write(self, text: str) -> int:
        self.chunks.append(text)
        return len(text)

    def flush(self) -> None:
        return None


def test_none_mode_is_inert() -> None:
    cue = Cue("none")
    cue.listening()
    cue.processing()
    cue.speaking()
    cue.idle()
    cue.error("boom")
    cue.close()
    assert not cue._terminal


def test_terminal_mode_draws_and_clears(monkeypatch) -> None:
    fake = _FakeStderr()
    monkeypatch.setattr(sys, "stderr", fake)
    cue = Cue("terminal")
    assert cue._terminal

    cue.processing("stt")
    cue.speaking()
    cue.close()

    text = "".join(fake.chunks)
    assert "AIVoice" in text
    assert "\r" in text  # single-line redraw, not a scrolling log


def test_repeated_state_without_detail_is_a_noop(monkeypatch) -> None:
    fake = _FakeStderr()
    monkeypatch.setattr(sys, "stderr", fake)
    cue = Cue("terminal")
    cue.idle()
    cue.idle()
    assert len(fake.chunks) == 0 or sum("idle" in c for c in fake.chunks) <= 1


def test_unknown_state_falls_back_to_idle(monkeypatch) -> None:
    fake = _FakeStderr()
    monkeypatch.setattr(sys, "stderr", fake)
    cue = Cue("terminal")
    cue.set("not-a-real-state")
    assert cue._state == "idle"
