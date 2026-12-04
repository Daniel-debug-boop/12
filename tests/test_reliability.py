"""Offline tests for the real-world audio reliability helpers."""

from __future__ import annotations

import numpy as np

from aivoice.audio import reliability

SR = 16_000


def test_mix_snr_changes_level():
    speech = np.ones(SR, dtype=np.float32) * 0.5
    noise = np.ones(SR, dtype=np.float32) * 0.1
    mixed = reliability.mix_snr(speech, noise, snr_db=0.0)
    assert mixed.shape == speech.shape
    # At 0 dB the noise is as loud as speech, so RMS should differ from clean.
    assert not np.array_equal(mixed, speech)


def test_mix_snr_handles_short_noise():
    speech = np.ones(SR * 2, dtype=np.float32) * 0.3
    noise = np.ones(SR, dtype=np.float32) * 0.1
    mixed = reliability.mix_snr(speech, noise, 10.0)
    assert mixed.shape == (SR * 2,)


def test_apply_distance_far_attenuates():
    audio = np.ones(SR, dtype=np.float32) * 0.5
    near = reliability.apply_distance(audio, gain=1.0)
    far = reliability.apply_distance(audio, gain=0.25, lowpass_hz=3000.0)
    assert float(np.max(np.abs(far))) <= float(np.max(np.abs(near))) + 1e-6


def test_overlap_voices_length():
    a = np.zeros(SR, dtype=np.float32)
    b = np.zeros(SR, dtype=np.float32)
    out = reliability.overlap_voices(a, b, offset_s=0.5)
    assert out.shape[0] >= SR + int(0.5 * SR)


def test_inject_dropout_zeros_segment():
    audio = np.ones(SR, dtype=np.float32)
    out = reliability.inject_dropout(audio, at_s=0.25, duration_s=0.25)
    assert float(np.max(np.abs(out[int(0.25 * SR):int(0.5 * SR)]))) == 0.0
    assert float(np.max(np.abs(out[:int(0.25 * SR)]))) > 0.0


def test_mix_for_condition_all():
    speech = np.ones(SR, dtype=np.float32) * 0.3
    noise = np.ones(SR, dtype=np.float32) * 0.1
    second = np.ones(SR, dtype=np.float32) * 0.2
    for cond in ("quiet", "street", "fan", "overlapping_voices"):
        for dist in ("near", "mid", "far"):
            out = reliability.mix_for_condition(speech, noise, cond, distance=dist,
                                                second_speech=second)
            assert out.shape == speech.shape
            assert np.isfinite(out).all()


def test_compute_wer():
    assert reliability.compute_wer("a b c d", "a b c d") == 0.0
    assert reliability.compute_wer("a b c d", "") == 1.0


def test_measure_lag_runs():
    res = reliability.measure_lag(np.zeros(SR, dtype=np.float32), speed=100.0)
    assert res["frames"] >= 0
    assert "late_blocks" in res


def test_peak_rss_mb_nonnegative():
    assert reliability.peak_rss_mb() >= 0.0


def test_peak_rss_is_at_least_current_rss():
    """`peak` is the high-water mark; it can never sit below the live value.

    Sample the live value first: reading /proc can allocate, so a peak captured
    before that allocation is legitimately lower than a later live reading.
    """
    current = reliability.current_rss_mb()
    assert current >= 0.0
    assert reliability.peak_rss_mb() >= current - 1.0


def test_run_result_as_dict():
    r = reliability.RunResult(condition="quiet", distance="near", snr_db=None)
    d = r.as_dict()
    assert d["condition"] == "quiet"
    assert d["distance"] == "near"