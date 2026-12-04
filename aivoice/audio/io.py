"""PortAudio device discovery, capture and playback.

Design notes
------------
* Everything here is lazy: `import aivoice.audio.io` never touches the sound
  card, so tests and `--once file.wav` work on headless machines.
* Device selection accepts a case-insensitive substring, because PulseAudio
  exposes the same sink under several names ("AI_Virtual_Mic",
  "AI_Voice_Output", "ai_virtual_mic.monitor").
* If a PulseAudio/PipeWire sink exists but PortAudio only shows a generic
  "pulse" device, we route via the `PULSE_SINK` / `PULSE_SOURCE` environment
  variables before opening the stream.
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..config import AudioConfig, RecoveryConfig
from ..errors import AudioDeviceError, AudioRecoveryError
from .resample import StreamResampler, resample

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Discovery
# --------------------------------------------------------------------------- #
def _sd():
    import sounddevice as sd  # local import: PortAudio init is not free

    return sd


def list_devices() -> str:
    sd = _sd()
    try:
        devices = sd.query_devices()
        default_in, default_out = sd.default.device
    except Exception as exc:
        raise AudioDeviceError(
            f"PortAudio could not enumerate devices: {exc}",
            hint="is PulseAudio/PipeWire running? try `pactl info` and `arecord -l`",
        ) from exc
    lines = ["idx  in  out  rate     name"]
    for i, d in enumerate(devices):
        mark = ""
        if i == default_in:
            mark += " [default in]"
        if i == default_out:
            mark += " [default out]"
        lines.append(
            f"{i:>3}  {d['max_input_channels']:>2}  {d['max_output_channels']:>3}  "
            f"{int(d['default_samplerate']):>6}  {d['name']}{mark}"
        )
    return "\n".join(lines)


def pactl_sinks() -> list[str]:
    if not shutil.which("pactl"):
        return []
    try:
        out = subprocess.run(
            ["pactl", "list", "short", "sinks"], check=False, capture_output=True, text=True, timeout=3
        )
        if out.returncode != 0:
            return []
        return [line.split("\t")[1] for line in out.stdout.splitlines() if "\t" in line]
    except (OSError, subprocess.SubprocessError):
        return []


def pactl_sources() -> list[str]:
    if not shutil.which("pactl"):
        return []
    try:
        out = subprocess.run(
            ["pactl", "list", "short", "sources"], check=False, capture_output=True, text=True, timeout=3
        )
        if out.returncode != 0:
            return []
        return [line.split("\t")[1] for line in out.stdout.splitlines() if "\t" in line]
    except (OSError, subprocess.SubprocessError):
        return []


def _find(devices, query: str, kind: str) -> int | None:
    key = "max_input_channels" if kind == "input" else "max_output_channels"
    q = query.strip().lower()
    if not q:
        return None
    exact, partial = [], []
    for i, d in enumerate(devices):
        if d[key] <= 0:
            continue
        name = str(d["name"]).lower()
        if name == q:
            exact.append(i)
        elif q in name or name in q:
            partial.append(i)
    if exact:
        return exact[0]
    return partial[0] if partial else None


def _pulse_device(devices, kind: str) -> int | None:
    """Prefer PortAudio's explicit `pulse` device when routing via env vars."""
    key = "max_input_channels" if kind == "input" else "max_output_channels"
    for i, d in enumerate(devices):
        if d[key] > 0 and "pulse" in str(d["name"]).lower():
            return i
    return None


@dataclass
class DeviceChoice:
    index: int | None
    label: str
    via_env: bool = False


def resolve_input(cfg: AudioConfig) -> DeviceChoice:
    if not cfg.input_device:
        return DeviceChoice(None, "system default")
    sd = _sd()
    try:
        devices = sd.query_devices()
    except Exception as exc:
        raise AudioDeviceError(f"cannot enumerate input devices: {exc}") from exc
    idx = _find(devices, str(cfg.input_device), "input")
    if idx is not None:
        return DeviceChoice(idx, str(devices[idx]["name"]))
    # Pulse source fallback (e.g. a remapped mic not exposed by PortAudio).
    for src in pactl_sources():
        if str(cfg.input_device).lower() in src.lower():
            os.environ["PULSE_SOURCE"] = src
            idx = _pulse_device(devices, "input")
            log.info("routing capture through PULSE_SOURCE=%s", src)
            return DeviceChoice(idx, src, via_env=True)
    raise AudioDeviceError(
        f"input device {cfg.input_device!r} not found",
        hint="run `aivoice devices` and set audio.input_device to a substring of its name",
    )


def resolve_output(cfg: AudioConfig) -> DeviceChoice:
    sd = _sd()
    try:
        devices = sd.query_devices()
    except Exception as exc:
        raise AudioDeviceError(f"cannot enumerate output devices: {exc}") from exc
    idx = _find(devices, str(cfg.output_device), "output")
    if idx is not None:
        return DeviceChoice(idx, str(devices[idx]["name"]))
    for sink in pactl_sinks():
        if str(cfg.output_device).lower() in sink.lower():
            os.environ["PULSE_SINK"] = sink
            idx = _pulse_device(devices, "output")
            log.info("routing playback through PULSE_SINK=%s", sink)
            return DeviceChoice(idx, sink, via_env=True)
    if cfg.allow_default_output_fallback:
        try:
            default = sd.query_devices(kind="output")
            log.warning(
                "output %r not found; falling back to default output %r",
                cfg.output_device,
                default["name"],
            )
            return DeviceChoice(None, f"default ({default['name']})")
        except Exception as exc:  # noqa: BLE001
            log.debug("default output probe failed: %s", exc)
    raise AudioDeviceError(
        f"output device {cfg.output_device!r} not found",
        hint=(
            "create the virtual mic first: `sudo ./scripts/virtual_mic.sh on` "
            "(or `aivoice route on`), then run `aivoice devices`"
        ),
    )


# --------------------------------------------------------------------------- #
# Capture
# --------------------------------------------------------------------------- #
class AudioCapture:
    """Push-model capture: every block is handed to `on_frame` on the audio thread.

    Mid-session recovery
    --------------------
    The PortAudio callback runs on the sound-card thread. When the device dies
    mid-call (USB unplug, PulseAudio restart, Bluetooth dropout) the callback
    receives ``status`` errors on every block. After
    ``recovery.max_consecutive_errors`` consecutive failures the stream is
    considered unhealthy and :meth:`recover` reopens it transparently, so a
    transient device loss does not kill the whole session.

    ``recover`` is safe to call from any thread (the watchdog drives it); it
    stops the old stream, resets error counters, and opens a fresh one with the
    same settings. All reopen attempts are bounded by
    ``recovery.recovery_attempts`` with exponential backoff capped at
    ``recovery.recovery_max_backoff_s``. After ``recovery.recovery_max_cycles``
    failed cycles, :class:`AudioRecoveryError` is raised and the operator must
    restart.
    """

    def __init__(
        self,
        cfg: AudioConfig,
        on_frame: Callable[[np.ndarray], None],
        *,
        device: int | None = None,
        rate: int | None = None,
        recovery: RecoveryConfig | None = None,
    ) -> None:
        self.cfg = cfg
        self.on_frame = on_frame
        self.target_rate = rate or cfg.capture_rate
        self.device = device
        self.stream: Any = None
        self.device_rate = self.target_rate
        self._resampler: StreamResampler | None = None
        self._overflows = 0
        self._last_status_log = 0.0
        self._recovery = recovery or RecoveryConfig()
        self._lock = threading.RLock()
        self._consecutive_errors = 0
        self._healthy = True
        self._recovery_cycles = 0
        self._recovering = False

    def _choose_rate(self) -> int:
        sd = _sd()
        try:
            sd.check_input_settings(
                device=self.device,
                channels=self.cfg.channels,
                samplerate=self.target_rate,
                dtype="float32",
            )
            return self.target_rate
        except Exception:  # noqa: BLE001
            try:
                info = sd.query_devices(self.device, "input")
                fallback = int(info["default_samplerate"])
            except Exception:  # noqa: BLE001
                fallback = 48000
            log.info("input does not accept %d Hz; capturing at %d Hz and resampling", self.target_rate, fallback)
            return fallback

    def start(self) -> AudioCapture:
        sd = _sd()
        self.device_rate = self._choose_rate()
        if self.device_rate != self.target_rate:
            self._resampler = StreamResampler(self.device_rate, self.target_rate)
        block = max(1, int(self.device_rate * self.cfg.block_ms / 1000))

        def callback(indata, frames, time_info, status):
            if status:
                self._record_callback_error()
                now = time.monotonic()
                if now - self._last_status_log > 5:
                    self._last_status_log = now
                    self._overflows += 1
                    log.warning("capture status: %s", status)
            mono = np.asarray(indata[:, 0], dtype=np.float32).copy()
            if self._resampler is not None:
                mono = self._resampler.process(mono)
            try:
                self.on_frame(mono)
            except Exception:
                self._record_callback_error()
                log.exception("on_frame handler failed; dropping block")

        def _open() -> Any:
            stream = sd.InputStream(
                samplerate=self.device_rate,
                blocksize=block,
                device=self.device,
                channels=self.cfg.channels,
                dtype="float32",
                latency="low",
                callback=callback,
            )
            stream.start()
            return stream

        try:
            # A server or USB interface that is still coming up refuses the
            # first open and accepts the next one; retrying turns the most
            # common first-run failure into a two-second pause.
            from .reconnect import open_with_retry

            self.stream = open_with_retry(_open, label="input stream")
        except Exception as exc:
            with self._lock:
                self._healthy = False
            raise AudioDeviceError(
                f"cannot open input stream: {exc}",
                hint=(
                    "check `aivoice devices` and that PulseAudio/PipeWire is running; "
                    "if the device was just plugged in, run again"
                ),
            ) from exc
        with self._lock:
            self._healthy = True
            self._consecutive_errors = 0
            self._recovering = False
        log.info(
            "capture started: device=%s rate=%d block=%dms",
            self.device if self.device is not None else "default",
            self.device_rate,
            self.cfg.block_ms,
        )
        return self

    def _record_callback_error(self) -> None:
        """Called from the PortAudio callback on every status/failure."""
        with self._lock:
            self._consecutive_errors += 1
            if self._consecutive_errors >= self._recovery.max_consecutive_errors:
                self._healthy = False

    def is_healthy(self) -> bool:
        """True while the stream is open and below the error threshold."""
        with self._lock:
            return self._healthy and self.stream is not None

    def recover(self) -> None:
        """Reopen the capture stream after a mid-session device loss.

        Safe to call from any thread. After ``recovery_max_cycles`` failed
        cycles raises :class:`AudioRecoveryError`.
        """
        with self._lock:
            if self._recovering:
                return
            self._recovering = True

        try:
            backoff = self._recovery.recovery_backoff_s
            for cycle in range(1, self._recovery.recovery_max_cycles + 1):
                self._recovery_cycles = cycle
                log.warning(
                    "capture recovery cycle %d/%d: reopening input stream",
                    cycle, self._recovery.recovery_max_cycles,
                )
                self.stop()
                try:
                    self.start()
                    with self._lock:
                        self._healthy = True
                        self._consecutive_errors = 0
                        self._recovering = False
                    log.info("capture recovered after cycle %d", cycle)
                    return
                except Exception as exc:  # noqa: BLE001 - PortAudio raises its own types
                    log.warning("capture recovery cycle %d failed: %s", cycle, exc)
                    if cycle < self._recovery.recovery_max_cycles:
                        time.sleep(min(backoff, self._recovery.recovery_max_backoff_s))
                        backoff = min(backoff * 2, self._recovery.recovery_max_backoff_s)
            with self._lock:
                self._healthy = False
                self._recovering = False
            raise AudioRecoveryError(
                f"capture recovery exhausted after {self._recovery.recovery_max_cycles} cycles",
                hint="unplug/replug the device or restart PulseAudio/PipeWire, then run again",
            )
        finally:
            with self._lock:
                self._recovering = False

    def stop(self) -> None:
        with self._lock:
            stream = self.stream
            self.stream = None
        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:  # noqa: BLE001
                log.debug("capture stream stop/close failed; device may already be gone")
        with self._lock:
            self.stream = None
            self._buf = np.zeros(0, dtype=np.float32)
            self._pos = 0

    def __enter__(self) -> AudioCapture:  # noqa: PYI034 - typing.Self needs 3.11
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()


# --------------------------------------------------------------------------- #
# Playback
# --------------------------------------------------------------------------- #
class AudioPlayer:
    """Low-latency push-to-play buffer. Safe to call `play` from any thread.

    Mid-session recovery
    --------------------
    Mirrors :class:`AudioCapture`: when the output device dies mid-call the
    callback logs underrun/overflow errors on every block. After
    ``recovery.max_consecutive_errors`` consecutive failures
    :meth:`recover` reopens the stream transparently so a transient output
    device loss does not drop the conversation.
    """

    def __init__(self, cfg: AudioConfig, *, device: int | None = None, recovery: RecoveryConfig | None = None) -> None:
        self.cfg = cfg
        self.device = device
        self.stream: Any = None
        self._buf = np.zeros(0, dtype=np.float32)
        self._pos = 0
        self._lock = threading.RLock()
        self._rate = 24000
        self._generation = 0
        self._max_seconds = 60.0
        self._underruns = 0
        self._recovery = recovery or RecoveryConfig()
        self._consecutive_errors = 0
        self._healthy = True
        self._recovery_cycles = 0
        self._recovering = False

    def start(self, samplerate: int = 24000) -> AudioPlayer:
        sd = _sd()
        self._rate = samplerate
        try:
            sd.check_output_settings(device=self.device, channels=1, samplerate=samplerate, dtype="float32")
        except Exception:  # noqa: BLE001
            info = sd.query_devices(self.device, "output")
            self._rate = int(info["default_samplerate"])
            log.info("output does not accept %d Hz; playing at %d Hz", samplerate, self._rate)

        def callback(outdata, frames, time_info, status):
            if status:
                self._record_callback_error()
                self._underruns += 1
            with self._lock:
                avail = len(self._buf) - self._pos
                n = min(frames, avail)
                if n > 0:
                    outdata[:n, 0] = self._buf[self._pos : self._pos + n]
                    self._pos += n
                if n < frames:
                    outdata[n:, 0] = 0.0
                if self._pos >= len(self._buf):
                    self._buf = np.zeros(0, dtype=np.float32)
                    self._pos = 0

        try:
            self.stream = sd.OutputStream(
                samplerate=self._rate,
                device=self.device,
                channels=1,
                dtype="float32",
                latency="low",
                blocksize=0,
                callback=callback,
            )
            self.stream.start()
        except Exception as exc:
            with self._lock:
                self._healthy = False
            raise AudioDeviceError(f"cannot open output stream: {exc}") from exc
        with self._lock:
            self._healthy = True
            self._consecutive_errors = 0
            self._recovering = False
        return self

    def _record_callback_error(self) -> None:
        """Called from the PortAudio callback on every status/underrun."""
        with self._lock:
            self._consecutive_errors += 1
            if self._consecutive_errors >= self._recovery.max_consecutive_errors:
                self._healthy = False

    def is_healthy(self) -> bool:
        """True while the stream is open and below the error threshold."""
        with self._lock:
            return self._healthy and self.stream is not None

    def recover(self) -> None:
        """Reopen the playback stream after a mid-session device loss.

        Safe to call from any thread. After ``recovery_max_cycles`` failed
        cycles raises :class:`AudioRecoveryError`.
        """
        with self._lock:
            if self._recovering:
                return
            self._recovering = True

        try:
            backoff = self._recovery.recovery_backoff_s
            for cycle in range(1, self._recovery.recovery_max_cycles + 1):
                self._recovery_cycles = cycle
                log.warning(
                    "playback recovery cycle %d/%d: reopening output stream",
                    cycle, self._recovery.recovery_max_cycles,
                )
                self.stop()
                try:
                    self.start(samplerate=self._rate)
                    with self._lock:
                        self._healthy = True
                        self._consecutive_errors = 0
                        self._recovering = False
                    log.info("playback recovered after cycle %d", cycle)
                    return
                except Exception as exc:  # noqa: BLE001 - PortAudio raises its own types
                    log.warning("playback recovery cycle %d failed: %s", cycle, exc)
                    if cycle < self._recovery.recovery_max_cycles:
                        time.sleep(min(backoff, self._recovery.recovery_max_backoff_s))
                        backoff = min(backoff * 2, self._recovery.recovery_max_backoff_s)
            with self._lock:
                self._healthy = False
                self._recovering = False
            raise AudioRecoveryError(
                f"playback recovery exhausted after {self._recovery.recovery_max_cycles} cycles",
                hint="unplug/replug the output device or restart PulseAudio/PipeWire, then run again",
            )
        finally:
            with self._lock:
                self._recovering = False

    @property
    def rate(self) -> int:
        return self._rate

    def play(self, audio: np.ndarray, sample_rate: int, *, stop_first: bool = False) -> None:
        x = np.asarray(audio, dtype=np.float32).reshape(-1)
        if x.size == 0:
            return
        x = resample(x, sample_rate, self._rate)
        x = np.clip(x * float(self.cfg.output_volume), -1.0, 1.0)
        with self._lock:
            if stop_first:
                self._buf = np.zeros(0, dtype=np.float32)
                self._pos = 0
            # compact consumed prefix to keep memory bounded
            if self._pos > 0:
                self._buf = self._buf[self._pos :]
                self._pos = 0
            max_len = int(self._max_seconds * self._rate)
            if len(self._buf) + len(x) > max_len:
                drop = len(self._buf) + len(x) - max_len
                self._buf = self._buf[drop:]
            self._buf = np.concatenate([self._buf, x]) if self._buf.size else x

    def pending_seconds(self) -> float:
        with self._lock:
            return max(0, len(self._buf) - self._pos) / float(self._rate or 1)

    def flush(self) -> None:
        """Drop audio queued but not yet played, keeping the stream open.

        ``stop()`` closes the device, which then only the watchdog can reopen.
        A barge-in or an instant bypass must silence the stale reply *now*
        without adding a reopen, so it flushes the queue instead.
        """
        with self._lock:
            self._buf = np.zeros(0, dtype=np.float32)
            self._pos = 0
            self._generation += 1

    @property
    def playing(self) -> bool:
        return self.pending_seconds() > 0.005

    def stop(self) -> None:
        with self._lock:
            stream = self.stream
            self.stream = None
        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:  # noqa: BLE001
                log.debug("playback stream stop/close failed; device may already be gone")
        with self._lock:
            self.stream = None
            self._buf = np.zeros(0, dtype=np.float32)
            self._pos = 0
            self._generation += 1

    def wait_until_idle(self, timeout: float = 30.0) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if not self.playing:
                return True
            time.sleep(0.02)
        return False

    def close(self) -> None:
        self.stop()
        if self.stream is not None:
            try:
                self.stream.stop()
                self.stream.close()
            finally:
                self.stream = None

    def __enter__(self) -> AudioPlayer:  # noqa: PYI034 - typing.Self needs 3.11
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class WavPlayer:
    """Offline player used by `--once` and tests: accumulates then writes a WAV."""

    def __init__(self, path: str | Path, sample_rate: int = 24000) -> None:
        self.path = Path(path)
        self._rate = sample_rate
        self._chunks: list[np.ndarray] = []
        self._lock = threading.Lock()

    @property
    def rate(self) -> int:
        return self._rate

    def start(self, samplerate: int = 24000) -> WavPlayer:
        self._rate = samplerate
        return self

    def play(self, audio: np.ndarray, sample_rate: int, *, stop_first: bool = False) -> None:
        x = np.asarray(audio, dtype=np.float32).reshape(-1)
        if stop_first:
            with self._lock:
                self._chunks.clear()
        x = resample(x, sample_rate, self._rate)
        with self._lock:
            self._chunks.append(np.clip(x, -1.0, 1.0))

    def pending_seconds(self) -> float:
        return 0.0

    @property
    def playing(self) -> bool:
        return False

    def stop(self) -> None:
        with self._lock:
            self._chunks.clear()

    def wait_until_idle(self, timeout: float = 0.0) -> bool:
        return True

    def close(self) -> None:
        import soundfile as sf

        with self._lock:
            data = np.concatenate(self._chunks) if self._chunks else np.zeros(0, np.float32)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(self.path), data, self._rate, subtype="PCM_16")
        log.info("wrote %s (%.2f s @ %d Hz)", self.path, len(data) / self._rate, self._rate)

    def __enter__(self) -> WavPlayer:  # noqa: PYI034 - typing.Self needs 3.11
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def open_player(cfg: AudioConfig, *, wav_path: str | Path | None = None, samplerate: int = 24000, recovery: RecoveryConfig | None = None):
    """Return a live player, or a WavPlayer when `wav_path` is given."""
    if wav_path:
        return WavPlayer(wav_path, samplerate).start(samplerate)
    choice = resolve_output(cfg)
    player = AudioPlayer(cfg, device=choice.index, recovery=recovery).start(samplerate)
    log.info("playback started: %s", choice.label)
    return player


def read_wav(path: str | Path, target_rate: int | None = None) -> tuple[np.ndarray, int]:
    import soundfile as sf

    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    mono = data.mean(axis=1)
    if target_rate and sr != target_rate:
        mono = resample(mono, sr, target_rate)
        sr = target_rate
    return mono, sr


def write_wav(path: str | Path, audio: np.ndarray, sample_rate: int) -> None:
    import soundfile as sf

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.asarray(audio, dtype=np.float32), sample_rate, subtype="PCM_16")


__all__ = [
    "AudioCapture",
    "AudioPlayer",
    "DeviceChoice",
    "WavPlayer",
    "list_devices",
    "open_player",
    "pactl_sinks",
    "pactl_sources",
    "read_wav",
    "resolve_input",
    "resolve_output",
    "write_wav",
]
