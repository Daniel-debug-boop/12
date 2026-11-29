"""Offline tests for the simulated microphone and its stress harness helpers.

No model, no network and no sound card: the cadence generator, the paced feeder
and the NOIZEUS pickup path are all exercised with plain numpy + soundfile.
"""

from __future__ import annotations

import threading
import time
import zipfile
from pathlib import Path

import numpy as np
import pytest

from aivoice.audio.sim import (
    SimulatedMic,
    cadence_wav,
    load_archive,
    read_audio,
    resolve_source,
)

SR = 16_000


def test_cadence_is_exactly_the_requested_length_and_deterministic():
    a = cadence_wav(120.0, SR, seed=7)
    b = cadence_wav(120.0, SR, seed=7)
    assert a.shape == (120 * SR,)
    assert a.dtype == np.float32
    assert np.array_equal(a, b)
    assert np.isfinite(a).all()
    assert float(np.max(np.abs(a))) <= 0.95
    # Different seed -> different noise floor, same duration.
    c = cadence_wav(120.0, SR, seed=8)
    assert c.shape == a.shape and not np.array_equal(c, a)


def test_cadence_has_speech_like_bursts_and_pauses():
    a = cadence_wav(30.0, SR, seed=7)
    blocks = np.array_split(np.abs(a), 300)  # 100 ms windows
    rms = np.array([float(np.sqrt(np.mean(b * b))) for b in blocks])
    voiced = int(np.sum(rms > 0.02))
    quiet = int(np.sum(rms < 0.01))
    # Both states must be present, otherwise the VAD has nothing to segment.
    assert voiced >= 20, f"only {voiced}/300 windows were voiced"
    assert quiet >= 20, f"only {quiet}/300 windows were silent"


def test_simulated_mic_delivers_every_block_and_reaches_the_end():
    received: list[np.ndarray] = []
    audio = cadence_wav(2.0, SR)
    mic = SimulatedMic(audio, sample_rate=SR, block_ms=32, on_frame=received.append, speed=50.0).start()
    assert mic.join(timeout=10.0)
    mic.stop()
    assert mic.stats.frames == pytest.approx(len(audio) / mic.block, abs=1)
    assert sum(len(x) for x in received) == len(audio)
    assert mic.stats.callback_errors == 0
    assert all(len(x) == mic.block for x in received[:-1])


def test_simulated_mic_loops_until_stopped():
    seen = threading.Event()
    count = 0

    def on_frame(_frame: np.ndarray) -> None:
        nonlocal count
        count += 1
        if count >= 5:
            seen.set()

    mic = SimulatedMic(
        cadence_wav(0.1, SR), sample_rate=SR, block_ms=32, on_frame=on_frame,
        speed=100.0, loop=True,
    ).start()
    try:
        assert seen.wait(10.0)
    finally:
        mic.stop()
    # 0.1 s at 32 ms blocks is 4 blocks per pass; 5 callbacks means it looped.
    assert mic.stats.frames >= 5
    assert mic.stats.samples > len(cadence_wav(0.1, SR))


def test_simulated_mic_counts_a_slow_consumer_as_late():
    mic = SimulatedMic(np.zeros(SR // 2, np.float32), sample_rate=SR, block_ms=32, speed=4.0)

    def slow(_frame: np.ndarray) -> None:
        time.sleep(0.2)

    mic.on_frame = slow
    mic.start()
    mic.join(timeout=30.0)
    mic.stop()
    assert mic.stats.late_blocks > 0
    assert mic.stats.max_lag_ms >= 100.0


def test_resolve_source_prefers_a_wav_then_a_zip_then_the_cadence(tmp_path: Path):
    empty = tmp_path / "empty"
    empty.mkdir()
    audio, label = resolve_source(empty, sample_rate=SR, duration_s=3.0)
    assert label.startswith("synthetic:") and audio.shape == (3 * SR,)

    wav_dir = tmp_path / "wavs"
    wav_dir.mkdir()
    import soundfile as sf

    sf.write(wav_dir / "sp01.wav", np.zeros(SR, np.float32), SR)
    audio, label = resolve_source(wav_dir, sample_rate=SR)
    assert label.endswith("sp01.wav") and audio.shape == (SR,)

    zip_dir = tmp_path / "zips"
    zip_dir.mkdir()
    with zipfile.ZipFile(zip_dir / "Clean.zip", "w") as zf:
        zf.writestr("Clean.wav", _wav_bytes(np.zeros(SR, np.float32), SR))
        zf.writestr("sp01_babble_sn0.wav", _wav_bytes(np.ones(SR, np.float32) * 0.1, SR))
        zf.writestr("../escape.wav", _wav_bytes(np.zeros(4, np.float32), SR))
    audio, label = resolve_source(zip_dir, sample_rate=SR)
    assert "sp01_babble" in label, label
    assert audio.shape == (SR,)
    assert not (tmp_path / "escape.wav").exists()


def test_resampling_a_phone_band_wav_to_16k(tmp_path: Path):
    import soundfile as sf

    p = tmp_path / "8k.wav"
    sf.write(p, np.zeros(8000, np.float32), 8000)
    audio, label = read_audio(p, SR), "read"
    assert audio.shape == (SR,)
    assert label == "read"


def test_load_archive_rejects_a_broken_zip(tmp_path: Path):
    bad = tmp_path / "bad.zip"
    bad.write_bytes(b"not a zip")
    assert load_archive(bad, SR) is None


def _wav_bytes(audio: np.ndarray, sr: int) -> bytes:
    import io

    import soundfile as sf

    buf = io.BytesIO()
    sf.write(buf, audio, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()
