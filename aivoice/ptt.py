"""Push-to-talk: exact speech boundaries without silence guessing.

The segmenter keeps a short pre-roll ring buffer, records only while the key is
held, and finalises the utterance the instant the key is released. Three input
sources are supported:

* a Unix socket (`down` / `up` / `toggle` lines) - works with any global hotkey
  tool, Waydroid bridge, Stream Deck, or a tiny shell script;
* raw stdin (`--ptt-stdin`) - press Enter to start, Enter again to stop;
* a global key via the optional `pynput` package (`--ptt-key space`).
"""

from __future__ import annotations

import logging
import os
import socket
import sys
import threading
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from .audio.vad import SpeechSegment
from .config import VadConfig

log = logging.getLogger(__name__)


class PttSegmenter:
    """Frame-in / utterance-out segmenter driven by press/release, not VAD."""

    def __init__(
        self,
        cfg: VadConfig,
        sample_rate: int = 16000,
        *,
        on_speech_start: Callable[[], None] | None = None,
        frame_samples: int = 512,
    ) -> None:
        self.cfg = cfg
        self.sample_rate = sample_rate
        self.frame_samples = frame_samples
        self.on_speech_start = on_speech_start
        self._ring: deque[np.ndarray] = deque(
            maxlen=max(1, round(cfg.pre_roll_ms / 1000 * sample_rate / frame_samples))
        )
        self._speech: list[np.ndarray] = []
        self._speech_samples = 0
        self._pos = 0
        self._start_sample = 0
        self._active = False
        self._min_speech = int(cfg.min_speech_ms * sample_rate / 1000)
        self._max_speech = int(cfg.max_utterance_s * sample_rate)

    @property
    def is_speaking(self) -> bool:
        return self._active

    @property
    def active(self) -> bool:
        return self._active

    def press(self) -> None:
        if self._active:
            return
        self._active = True
        self._speech = list(self._ring)
        self._speech_samples = sum(f.size for f in self._speech)
        self._start_sample = max(0, self._pos - self._speech_samples)
        if self.on_speech_start:
            try:
                self.on_speech_start()
            except Exception:
                log.exception("on_speech_start callback failed")

    def release(self) -> list[SpeechSegment]:
        if not self._active:
            return []
        self._active = False
        seg = self._finish()
        return [seg] if seg is not None else []

    def feed(self, frame: np.ndarray) -> list[SpeechSegment]:
        frame = np.asarray(frame, dtype=np.float32).reshape(-1)
        if frame.size == 0:
            return []
        self._pos += frame.size
        self._ring.append(frame.copy())
        if not self._active:
            return []
        self._speech.append(frame.copy())
        self._speech_samples += frame.size
        if self._speech_samples >= self._max_speech:
            # Hard cut, but stay pressed so the user can keep talking.
            self._active = False
            seg = self._finish()
            return [seg] if seg is not None else []
        return []

    def flush(self) -> list[SpeechSegment]:
        return self.release()

    def reset(self) -> None:
        self._ring.clear()
        self._speech.clear()
        self._speech_samples = 0
        self._active = False

    def set_min_silence_ms(self, ms: float) -> None:  # PTT has no silence wait
        self.cfg.min_silence_ms = int(ms)

    def _finish(self) -> SpeechSegment | None:
        audio = np.concatenate(self._speech) if self._speech else np.zeros(0, np.float32)
        voiced = audio.size
        self._speech = []
        self._speech_samples = 0
        self._ring.clear()
        if voiced < self._min_speech:
            log.debug("PTT blip discarded: %.0f ms", 1000 * voiced / self.sample_rate)
            return None
        end_s = self._pos / self.sample_rate
        start_s = max(0.0, self._start_sample / self.sample_rate)
        return SpeechSegment(audio, start_s, end_s, self.sample_rate)


# --------------------------------------------------------------------------- #
# Trigger sources
# --------------------------------------------------------------------------- #
class PttSocket:
    """Unix-socket control channel: `down`, `up`, `toggle`."""

    def __init__(
        self,
        path: str | Path,
        on_down: Callable[[], None],
        on_up: Callable[[], None],
        *,
        label: str = "PTT",
    ) -> None:
        self.label = label
        self.path = Path(path)
        self.on_down = on_down
        self.on_up = on_up
        self._sock: socket.socket | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._down = False

    def start(self) -> PttSocket:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            self.path.unlink()
        self._sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._sock.bind(str(self.path))
        os.chmod(self.path, 0o600)
        self._sock.listen(4)
        self._sock.settimeout(0.2)
        self._thread = threading.Thread(
            target=self._serve, name="aivoice-ptt-socket", daemon=True
        )
        self._thread.start()
        log.info("%s socket listening on %s", self.label, self.path)
        return self

    def _serve(self) -> None:
        assert self._sock is not None
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            with conn:
                conn.settimeout(0.5)
                try:
                    data = conn.recv(64).decode("utf-8", "ignore").strip().lower()
                except OSError:
                    continue
                self._dispatch(data)

    def _dispatch(self, cmd: str) -> None:
        if cmd in ("down", "press", "start"):
            if not self._down:
                self._down = True
                self.on_down()
        elif cmd in ("up", "release", "stop"):
            if self._down:
                self._down = False
                self.on_up()
        elif cmd == "toggle":
            self._dispatch("up" if self._down else "down")
        elif cmd:
            log.debug("unknown %s command %r", self.label, cmd)

    def close(self) -> None:
        self._stop.set()
        if self._sock is not None:
            try:
                self._sock.close()
            finally:
                self._sock = None
        self.path.unlink(missing_ok=True)


class StdinToggle:
    """Line-based toggle: Enter starts, Enter again stops."""

    def __init__(self, on_down: Callable[[], None], on_up: Callable[[], None]) -> None:
        self.on_down = on_down
        self.on_up = on_up
        self._down = False
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()

    def start(self) -> StdinToggle:
        self._thread = threading.Thread(target=self._loop, name="aivoice-ptt-stdin", daemon=True)
        self._thread.start()
        log.info("PTT stdin enabled: press Enter to start/stop")
        return self

    def _loop(self) -> None:
        while not self._stop.is_set():
            line = sys.stdin.readline()
            if line == "":
                return
            if self._down:
                self._down = False
                self.on_up()
            else:
                self._down = True
                self.on_down()

    def close(self) -> None:
        self._stop.set()


class KeyListener:
    """Global key listener using the optional `pynput` package."""

    def __init__(
        self,
        key: str,
        on_down: Callable[[], None],
        on_up: Callable[[], None],
    ) -> None:
        self.key_name = key.strip().lower()
        self.on_down = on_down
        self.on_up = on_up
        self._listener: Any = None

    def _resolve(self):
        from pynput import keyboard

        if len(self.key_name) == 1:
            return keyboard.KeyCode.from_char(self.key_name)
        named = getattr(keyboard.Key, self.key_name, None)
        if named is None:
            raise ValueError(f"unknown key {self.key_name!r}")
        return named

    def start(self) -> KeyListener:
        try:
            from pynput import keyboard
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError(
                "pynput is not installed; use --ptt-socket or --ptt-stdin instead"
            ) from exc
        target = self._resolve()

        def normalize(event) -> bool:
            if isinstance(target, keyboard.KeyCode):
                return getattr(event, "char", None) == target.char
            return event == target

        def on_press(event) -> None:
            if normalize(event):
                self.on_down()

        def on_release(event) -> None:
            if normalize(event):
                self.on_up()

        self._listener = keyboard.Listener(on_press=on_press, on_release=on_release)
        self._listener.start()
        log.info("PTT key %r armed (pynput)", self.key_name)
        return self

    def close(self) -> None:
        if self._listener is not None:
            self._listener.stop()
            self._listener = None


def send_command(path: str | Path, command: str) -> None:
    """Helper for scripts/tests: send `down`, `up` or `toggle` to the socket."""
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.connect(str(path))
        sock.sendall(command.encode("utf-8"))


__all__ = [
    "KeyListener",
    "PttSegmenter",
    "PttSocket",
    "StdinToggle",
    "send_command",
]
