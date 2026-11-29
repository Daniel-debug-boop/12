"""Processing feedback: a clean terminal status line and optional desktop toast.

The goal is simple: you should always know whether your last sentence is still
moving through the pipeline, so you do not start a second one on top of it.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
import sys
import threading
import time

log = logging.getLogger(__name__)

_ICONS = {
    "idle": "○",
    "listening": "●",
    "processing": "◐",
    "speaking": "▶",
    "error": "✕",
}
_COLORS = {
    "idle": "\033[2m",
    "listening": "\033[36m",
    "processing": "\033[33m",
    "speaking": "\033[32m",
    "error": "\033[31m",
}
_RESET = "\033[0m"


class Cue:
    def __init__(self, mode: str = "terminal", *, notify: bool = False) -> None:
        self.mode = mode or "none"
        self.notify = notify
        self._terminal = self.mode in ("terminal", "both") and sys.stderr.isatty()
        self._toast = self.mode in ("notify", "both") or notify
        self._lock = threading.Lock()
        self._state = "idle"
        self._t0 = 0.0
        self._notify_bin = shutil.which("notify-send") if self._toast else None
        if self._toast and not self._notify_bin:
            log.debug("notify-send not available; desktop cue disabled")

    # ------------------------------------------------------------------ #
    def set(self, state: str, detail: str = "") -> None:
        state = state if state in _ICONS else "idle"
        with self._lock:
            if state == self._state and not detail:
                return
            self._state = state
            self._t0 = time.perf_counter()
            if self._terminal:
                self._draw(state, detail)
        if self._notify_bin and state in ("processing", "speaking", "error"):
            self._toast_now(state, detail)

    def listening(self) -> None:
        self.set("listening", "mic open")

    def processing(self, detail: str = "transcribing") -> None:
        self.set("processing", detail)

    def speaking(self) -> None:
        self.set("speaking", "playing")

    def idle(self) -> None:
        self.set("idle")

    def error(self, detail: str = "") -> None:
        self.set("error", detail)

    def close(self) -> None:
        if self._terminal:
            with self._lock:
                sys.stderr.write("\r\033[K")
                sys.stderr.flush()

    # ------------------------------------------------------------------ #
    def _draw(self, state: str, detail: str) -> None:
        color = _COLORS.get(state, "")
        text = f"{_ICONS[state]} AIVoice {state}"
        if detail:
            text += f" · {detail}"
        sys.stderr.write(f"\r\033[K{color}{text}{_RESET}")
        sys.stderr.flush()

    def _toast_now(self, state: str, detail: str) -> None:
        title = {"processing": "Processing", "speaking": "Speaking", "error": "Error"}.get(
            state, "AIVoice"
        )
        body = detail or state
        notify_bin = self._notify_bin
        if not notify_bin:
            return
        try:
            subprocess.Popen(
                [notify_bin, "-a", "AIVoice", "-t", "1500", title, body],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except OSError:
            pass


__all__ = ["Cue"]
