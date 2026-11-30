"""Simulated microphone: drive the live capture path without a sound card.

The product's live path starts at a PortAudio callback. CI machines (and this
container) have no ``/dev/snd``, so the callback is replaced by a thread that
hands 32 ms blocks to the same consumer on a wall-clock schedule. Everything
downstream - VAD, denoise, STT, queues, barge-in - is the real implementation.

Two source helpers make it self-contained:

* :func:`cadence_wav` synthesises 120 s of speech-like cadence, pauses and
  background noise with numpy only (zero downloads).
* :func:`resolve_source` picks up the first ``.wav`` or ``.zip`` dropped into
  ``/content`` (the NOIZEUS corpus layout), with careless archive entries
  rejected rather than extracted.

NOIZEUS is free for non-commercial research use; the generated cadence is
synthetic and carries no licence.
"""

from __future__ import annotations

import logging
import shutil
import tempfile
import threading
import time
import zipfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .resample import resample

log = logging.getLogger(__name__)

DEFAULT_CONTENT_DIR = Path("/content")
MAX_ARCHIVE_MEMBERS = 2_000


def cadence_wav(
    duration_s: float = 120.0,
    sample_rate: int = 16_000,
    *,
    seed: int = 7,
) -> np.ndarray:
    """A deterministic 120 s stand-in for a noisy microphone.

    Speech-like bursts (harmonic stacks with formant emphasis and a 4 Hz
    syllabic envelope) alternate with pauses over a noise floor, so the VAD has
    real onsets and offsets to find and STT receives something phonetically
    non-trivial. No model, no download, no corpus licence.
    """
    if duration_s <= 0:
        raise ValueError("duration_s must be positive")
    rng = np.random.default_rng(seed)
    n = round(duration_s * sample_rate)
    out = rng.standard_normal(n).astype(np.float32) * 0.0025  # ~ -52 dBFS floor
    # 50 Hz mains hum, a common real-world contaminant.
    t = np.arange(n, dtype=np.float32) / sample_rate
    out += (0.0015 * np.sin(2 * np.pi * 50.0 * t)).astype(np.float32)

    pos = int(0.8 * sample_rate)
    while pos < n:
        burst_s = float(rng.uniform(2.0, 4.6))
        burst_n = min(int(burst_s * sample_rate), n - pos)
        if burst_n <= 0:
            break
        tb = np.arange(burst_n, dtype=np.float32) / sample_rate
        # A vowel-ish source: f0 drifts, harmonics decay, formants colour it.
        f0 = float(rng.uniform(95.0, 165.0)) * (1.0 + 0.06 * np.sin(2 * np.pi * 0.7 * tb))
        phase = 2 * np.pi * np.cumsum(f0, dtype=np.float64) / sample_rate
        voice = np.zeros(burst_n, dtype=np.float32)
        for k in range(1, 12):
            voice += (1.0 / k) * np.sin(k * phase).astype(np.float32)
        formant = (
            1.0
            + 0.5 * np.sin(2 * np.pi * 700.0 * tb)
            + 0.3 * np.sin(2 * np.pi * 1220.0 * tb)
        ).astype(np.float32)
        syllabic = (0.5 + 0.5 * np.sin(2 * np.pi * 3.6 * tb - np.pi / 2)).astype(np.float32) ** 0.6
        envelope = np.ones(burst_n, dtype=np.float32)
        ramp = min(burst_n // 4, int(0.05 * sample_rate))
        if ramp > 1:
            envelope[:ramp] = np.linspace(0.0, 1.0, ramp, dtype=np.float32)
            envelope[-ramp:] = np.linspace(1.0, 0.0, ramp, dtype=np.float32)
        amp = float(rng.uniform(0.12, 0.28))
        out[pos : pos + burst_n] += (amp * voice * formant * syllabic * envelope).astype(np.float32)
        pos += burst_n + int(float(rng.uniform(1.2, 2.8)) * sample_rate)

    peak = float(np.max(np.abs(out))) if out.size else 0.0
    if peak > 0.95:
        out *= 0.95 / peak
    return out.astype(np.float32)


def _safe_members(archive: zipfile.ZipFile) -> list[str]:
    names: list[str] = []
    for info in archive.infolist()[:MAX_ARCHIVE_MEMBERS]:
        name = info.filename.replace("\\", "/")
        if info.is_dir() or not name.lower().endswith(".wav"):
            continue
        if name.startswith("/") or ".." in Path(name).parts:
            log.warning("skipping unsafe archive member: %s", info.filename)
            continue
        names.append(info.filename)
    return names


def _extract_wavs(archive_path: Path, dest: Path, prefer: str | None = None) -> list[Path]:
    with zipfile.ZipFile(archive_path) as zf:
        members = _safe_members(zf)
        if not members:
            return []
        # NOIZEUS ships Clean.wav plus one noisy variant per sentence; prefer
        # the noisy one so denoise/VAD have something to work on. ``prefer``
        # picks a sentence ("sp07") instead of always taking sp01.
        members.sort(
            key=lambda n: (
                prefer is not None and prefer.lower() not in Path(n).name.lower(),
                "clean" in Path(n).name.lower(),
                n,
            )
        )
        out: list[Path] = []
        for member in members:
            target = dest / Path(member.replace("\\", "/")).name
            if target.exists():
                continue
            with zf.open(member) as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst, length=1 << 20)
            out.append(target)
    return out


def _first_wav(directory: Path) -> Path | None:
    wavs = sorted(p for p in directory.rglob("*") if p.suffix.lower() == ".wav" and p.is_file())
    return wavs[0] if wavs else None


def read_audio(path: str | Path, sample_rate: int = 16_000) -> np.ndarray:
    """Read any WAV as mono float32 at ``sample_rate``."""
    import soundfile as sf

    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return resample(data.mean(axis=1).astype(np.float32), sr, sample_rate)


def load_archive(
    archive_path: str | Path, sample_rate: int = 16_000, *, prefer: str | None = None
) -> tuple[np.ndarray, str] | None:
    """Extract the preferred WAV from a zip (NOIZEUS) and read it."""
    archive = Path(archive_path)
    dest = Path(tempfile.mkdtemp(prefix="aivoice-noiseus-"))
    try:
        extracted = _extract_wavs(archive, dest, prefer)
    except (OSError, zipfile.BadZipFile) as exc:
        log.warning("cannot read %s: %s", archive, exc)
        return None
    if not extracted:
        return None
    return read_audio(extracted[0], sample_rate), f"zip:{archive.name}/{extracted[0].name}"


def resolve_source(
    content_dir: str | Path = DEFAULT_CONTENT_DIR,
    *,
    sample_rate: int = 16_000,
    duration_s: float = 120.0,
    prefer: str | None = None,
) -> tuple[np.ndarray, str]:
    """Return ``(mono float32 @ sample_rate, label)``.

    Order: a WAV in ``content_dir`` -> the first usable WAV found inside any
    ``.zip`` there -> a synthetic cadence. The archive is extracted to a
    temporary directory that lives for the process, never over the workspace.
    """
    root = Path(content_dir)
    if root.is_dir():
        direct = _first_wav(root)
        if direct is not None:
            return read_audio(direct, sample_rate), f"wav:{direct}"
        for archive in sorted(root.glob("*.zip")):
            loaded = load_archive(archive, sample_rate, prefer=prefer)
            if loaded is not None:
                return loaded

    audio = cadence_wav(duration_s, sample_rate)
    return audio, f"synthetic:{duration_s:.0f}s"


@dataclass
class MicStats:
    frames: int = 0
    samples: int = 0
    late_blocks: int = 0
    max_lag_ms: float = 0.0
    callback_errors: int = 0
    elapsed_s: float = 0.0
    passes: int = 0

    @property
    def audio_s(self) -> float:
        return self._audio_s

    _audio_s: float = field(default=0.0, repr=False)

    def as_dict(self) -> dict[str, float | int]:
        return {
            "frames": self.frames,
            "audio_s": round(self._audio_s, 3),
            "elapsed_s": round(self.elapsed_s, 3),
            "passes": self.passes,
            "late_blocks": self.late_blocks,
            "max_lag_ms": round(self.max_lag_ms, 1),
            "callback_errors": self.callback_errors,
        }


class SimulatedMic:
    """A paced, thread-backed stand-in for :class:`AudioCapture`.

    ``speed`` > 1 sends the audio faster than real time (a load test, not a
    conversation); the pacing deadline is still absolute, so scheduling drift
    is measured as ``lag`` instead of being silently absorbed.
    """

    def __init__(
        self,
        audio: np.ndarray,
        *,
        sample_rate: int = 16_000,
        block_ms: int = 32,
        on_frame: Callable[[np.ndarray], None] | None = None,
        speed: float = 1.0,
        loop: bool = False,
        realtime: bool = True,
        stop_event: threading.Event | None = None,
    ) -> None:
        if speed <= 0:
            raise ValueError("speed must be positive")
        self.audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        self.sample_rate = sample_rate
        self.block_ms = block_ms
        self.block = max(1, round(sample_rate * block_ms / 1000))
        self.on_frame = on_frame
        self.speed = float(speed)
        self.loop = loop
        self.realtime = realtime
        self._stop = stop_event or threading.Event()
        self._thread: threading.Thread | None = None
        self.stats = MicStats()

    @property
    def device_rate(self) -> int:
        return self.sample_rate

    @property
    def target_rate(self) -> int:
        return self.sample_rate

    def start(self) -> SimulatedMic:
        self._thread = threading.Thread(target=self._run, name="aivoice-sim-mic", daemon=True)
        self._thread.start()
        log.info(
            "simulated mic started: %.1f s @ %d Hz, %.0f ms blocks, %.2fx real time",
            len(self.audio) / self.sample_rate,
            self.sample_rate,
            self.block_ms,
            self.speed,
        )
        return self

    def _run(self) -> None:
        started = time.monotonic()
        fed_s = 0.0
        passes = 0
        try:
            while not self._stop.is_set():
                for i in range(0, len(self.audio), self.block):
                    if self._stop.is_set():
                        return
                    chunk = self.audio[i : i + self.block]
                    fed_s += len(chunk) / self.sample_rate
                    if self.realtime:
                        deadline = started + fed_s / self.speed
                        now = time.monotonic()
                        lag = now - deadline
                        if lag > 0.001:
                            self.stats.late_blocks += 1
                            self.stats.max_lag_ms = max(self.stats.max_lag_ms, lag * 1000)
                        else:
                            # Clamp: the clock can move between the check and the
                            # sleep, and a negative value would raise.
                            time.sleep(min(0.05, max(0.0, -lag)))
                    if self.on_frame is not None:
                        try:
                            self.on_frame(chunk.copy())
                        except Exception:  # a consumer bug must not kill the mic
                            self.stats.callback_errors += 1
                            log.exception("simulated mic callback failed")
                    self.stats.frames += 1
                    self.stats.samples += len(chunk)
                passes += 1
                if not self.loop:
                    return
        finally:
            self.stats.passes = passes
            self.stats.elapsed_s = time.monotonic() - started
            self.stats._audio_s = self.stats.samples / self.sample_rate

    def join(self, timeout: float | None = None) -> bool:
        """Wait for the feeder thread; True if it finished."""
        if self._thread is None:
            return True
        self._thread.join(timeout=timeout)
        return not self._thread.is_alive()

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None


__all__ = [
    "DEFAULT_CONTENT_DIR",
    "MicStats",
    "SimulatedMic",
    "cadence_wav",
    "load_archive",
    "read_audio",
    "resolve_source",
]
