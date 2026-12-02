"""Active-window detection and latency profiles.

Call/meeting apps want correctness; games and Discord push-to-talk want the
absolute minimum delay. This module watches the focused window and swaps a
small, allow-listed set of settings when the context changes.

Linux uses `xdotool`, `hyprctl` or `wmctrl`; Windows uses `pygetwindow` /
`win32gui`; macOS uses AppleScript. If none is available the watcher is a no-op
and the configured profile is kept.
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from .errors import ConfigError

log = logging.getLogger(__name__)

PROFILES: dict[str, dict] = {
    "balanced": {},
    "fast_call": {
        "vad.min_silence_ms": 260,
        "llm.enabled": False,
        "tts.first_chunk_min_chars": 8,
    },
    "accurate_rewrite": {
        "vad.min_silence_ms": 350,
        "llm.enabled": True,
        "llm.fast_skip.skip_if_grammatical": False,
        "llm.max_tokens": 48,
    },
    "low_latency": {
        "vad.min_silence_ms": 260,
        "llm.enabled": False,
        "tts.first_chunk_min_chars": 8,
    },
    "discord": {
        "vad.min_silence_ms": 260,
        "llm.enabled": False,
        "tts.first_chunk_min_chars": 8,
    },
    "game": {
        "vad.min_silence_ms": 240,
        "llm.enabled": False,
        "denoise.strength": 0.85,
        "tts.first_chunk_min_chars": 8,
    },
    "zoom": {
        "vad.min_silence_ms": 360,
        "llm.enabled": True,
    },
    "teams": {
        "vad.min_silence_ms": 360,
        "llm.enabled": True,
    },
    "meet": {
        "vad.min_silence_ms": 340,
        "llm.enabled": True,
    },
    "browser": {
        "vad.min_silence_ms": 320,
        "llm.enabled": True,
    },
}

_GAME_WORDS = {
    "steam", "steam_app", "epicgames", "valorant", "cs2", "counter-strike", "dota",
    "minecraft", "apex", "fortnite", "gta", "wow", "world of warcraft", "overwatch",
    "league of legends", "rocket league", "elden ring", "cyberpunk", "pubg", "rust",
    "destiny", "halo", "call of duty", "battle.net", "riot client",
}


@dataclass(frozen=True)
class ActiveWindow:
    app: str
    title: str = ""

    @property
    def text(self) -> str:
        return f"{self.app} {self.title}".strip().lower()


def _run(cmd: list[str], timeout: float = 1.0) -> str:
    try:
        out = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return ""
    return out.stdout.strip() if out.returncode == 0 else ""


def detect_active_window() -> ActiveWindow | None:
    """Best-effort focused-window lookup across Linux, Windows and macOS."""
    # Linux / X11
    if shutil.which("xdotool"):
        cls = _run(["xdotool", "getactivewindow", "getwindowclassname"])
        if cls:
            title = _run(["xdotool", "getactivewindow", "getwindowname"])
            return ActiveWindow(cls, title)
    # Linux / Hyprland
    if shutil.which("hyprctl"):
        raw = _run(["hyprctl", "activewindow", "-j"])
        if raw:
            try:
                data = json.loads(raw)
                return ActiveWindow(str(data.get("class") or data.get("initialClass") or ""),
                                    str(data.get("title") or ""))
            except json.JSONDecodeError:
                pass
    # Linux / wmctrl fallback
    if shutil.which("wmctrl"):
        active = _run(["xprop", "-root", "_NET_ACTIVE_WINDOW"]) if shutil.which("xprop") else ""
        if active and "0x" in active:
            wid = active.split("0x")[-1].split()[0]
            raw = _run(["xprop", "-id", f"0x{wid}", "WM_CLASS", "_NET_WM_NAME"])
            if raw:
                cls = raw.split("WM_CLASS", 1)[-1].split("=", 1)[-1].strip().strip('"')
                title = raw.split("_NET_WM_NAME", 1)[-1].split("=", 1)[-1].strip().strip('"')
                return ActiveWindow(cls, title)
    # Windows
    try:  # pragma: no cover - platform specific
        import win32gui

        hwnd = win32gui.GetForegroundWindow()
        title = win32gui.GetWindowText(hwnd)
        cls = win32gui.GetClassName(hwnd)
        if title or cls:
            return ActiveWindow(cls, title)
    except Exception as exc:  # noqa: BLE001
        log.debug("win32 window probe failed: %s", exc)
    try:  # pragma: no cover - platform specific
        import pygetwindow as gw

        win = gw.getActiveWindow()
        if win is not None:
            return ActiveWindow(str(getattr(win, "title", "") or ""), "")
    except Exception as exc:  # noqa: BLE001
        log.debug("pygetwindow probe failed: %s", exc)
    # macOS
    if shutil.which("osascript"):
        app = _run([
            "osascript", "-e",
            'tell application "System Events" to get name of first application process whose frontmost is true',
        ])
        if app:
            return ActiveWindow(app, "")
    return None


def classify(window: ActiveWindow | None) -> str:
    if window is None:
        return "balanced"
    text = window.text
    if "discord" in text:
        return "discord"
    if "zoom" in text:
        return "zoom"
    if any(app in text for app in ("teams", "slack", "webex", "skype")):
        return "teams"
    if "meet.google" in text or ("google meet" in text) or ("meet" in text and "chrome" in text):
        return "meet"
    if any(word in text for word in _GAME_WORDS):
        return "game"
    if any(b in text for b in ("chrome", "chromium", "firefox", "edge", "safari", "brave")):
        return "browser"
    return "balanced"


_ALLOWED = {
    "vad.min_silence_ms",
    "llm.enabled",
    "llm.max_tokens",
    "llm.fast_skip.skip_if_grammatical",
    "denoise.strength",
    "tts.first_chunk_min_chars",
    "runtime.mode",
}


def set_dotted(obj, key: str, value) -> Any:
    """Set a dotted ``section.key`` path on a config object, creating nothing."""
    parts = key.split(".")
    cursor = obj
    for part in parts[:-1]:
        cursor = getattr(cursor, part)
    current = getattr(cursor, parts[-1])
    if isinstance(current, bool):
        value = bool(value)
    elif isinstance(current, int) and not isinstance(current, bool):
        value = int(value)
    elif isinstance(current, float):
        value = float(value)
    elif isinstance(current, str):
        value = str(value)
    setattr(cursor, parts[-1], value)
    return value


# Backwards-compatible alias for the pre-public name.
_set_dotted = set_dotted


def apply_profile(cfg, name: str) -> dict:
    if name not in PROFILES:
        raise ConfigError(f"unknown profile {name!r}", hint=f"use one of {', '.join(PROFILES)}")
    applied: dict = {}
    for dotted, value in PROFILES[name].items():
        if dotted not in _ALLOWED:
            continue
        _set_dotted(cfg, dotted, value)
        applied[dotted] = value
    cfg.runtime.profile = name
    return applied


class ProfileWatcher:
    def __init__(
        self,
        cfg,
        *,
        interval: float = 2.0,
        on_change: Callable[[str, str, dict], None] | None = None,
    ) -> None:
        self.cfg = cfg
        self.interval = max(0.25, float(interval))
        self.on_change = on_change
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._last: str | None = None

    def start(self) -> ProfileWatcher:
        self._thread = threading.Thread(target=self._loop, name="aivoice-profile", daemon=True)
        self._thread.start()
        return self

    def _loop(self) -> None:
        while not self._stop.wait(self.interval):
            window = detect_active_window()
            name = classify(window)
            if name == self._last:
                continue
            self._last = name
            applied = apply_profile(self.cfg, name)
            if self.on_change:
                try:
                    self.on_change(name, window.text if window else "", applied)
                except Exception:
                    log.exception("profile change callback failed")
            else:
                log.info("profile -> %s (%s)", name, window.text if window else "no window")

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None


__all__ = [
    "PROFILES",
    "ActiveWindow",
    "ProfileWatcher",
    "apply_profile",
    "classify",
    "detect_active_window",
]
