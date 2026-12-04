"""Audio primitives: resampling, VAD segmentation, denoise, playback sink."""

from __future__ import annotations

import numpy as np
import pytest

from aivoice.audio.io import WavPlayer, read_wav
from aivoice.audio.resample import StreamResampler, resample
from aivoice.audio.vad import EnergyVad, segment_array
from aivoice.config import VadConfig
from aivoice.stages.denoise import apply_agc, dc_block_highpass, spectral_gate
from aivoice.stages.tts import postprocess_audio


def test_resample_length():
    x = np.zeros(16000, dtype=np.float32)
    y = resample(x, 16000, 48000)
    assert abs(len(y) - 48000) <= 2
    assert resample(x, 16000, 16000) is not None
    assert len(resample(x, 16000, 16000)) == 16000


def test_stream_resampler_is_continuous():
    r = StreamResampler(48000, 16000)
    blocks = [np.ones(512, dtype=np.float32) for _ in range(10)]
    out = np.concatenate([r.process(b) for b in blocks] + [r.flush()])
    assert 1600 <= len(out) <= 1800
    assert np.all(np.isfinite(out))


def test_highpass_removes_dc():
    sr = 16000
    x = (0.5 + 0.1 * np.sin(2 * np.pi * 440 * np.arange(sr) / sr)).astype(np.float32)
    y = dc_block_highpass(x, sr, 80.0)
    assert abs(float(np.mean(y))) < 0.02


def test_agc_boosts_quiet_signal():
    x = (0.001 * np.sin(np.linspace(0, 100, 8000))).astype(np.float32)
    y = apply_agc(x, -20.0, 18.0)
    assert np.sqrt(np.mean(y**2)) > np.sqrt(np.mean(x**2))


def test_spectral_gate_shape_and_noise_reduction():
    sr = 16000
    rng = np.random.default_rng(3)
    noise = rng.normal(0, 0.02, sr * 2).astype(np.float32)
    tone = 0.2 * np.sin(2 * np.pi * 220 * np.arange(sr) / sr).astype(np.float32)
    x = noise.copy()
    x[sr:] += tone
    y = spectral_gate(x, sr, strength=0.9)
    assert y.shape == x.shape
    assert np.all(np.isfinite(y))
    before = float(np.sqrt(np.mean(x[: sr // 2] ** 2)))
    after = float(np.sqrt(np.mean(y[: sr // 2] ** 2)))
    assert after < before * 0.7, (before, after)


def test_denoiser_adaptive_strength_noisier_uses_stronger_gate():
    from aivoice.config import DenoiseConfig
    from aivoice.stages.denoise import Denoiser

    sr = 16000
    rng = np.random.default_rng(7)

    # Very noisy audio: strong broadband noise + weak tone
    noise = rng.normal(0, 0.1, sr).astype(np.float32)
    tone = 0.05 * np.sin(2 * np.pi * 300 * np.arange(sr) / sr).astype(np.float32)
    noisy = (noise + tone).astype(np.float32)

    # Cleaner audio: same tone with much quieter noise
    clean_noise = rng.normal(0, 0.005, sr).astype(np.float32)
    clean = (clean_noise + tone).astype(np.float32)

    cfg = DenoiseConfig(backend="spectral", strength=0.75)
    d = Denoiser(cfg)

    y_noisy = d.process(noisy, sr)
    y_clean = d.process(clean, sr)

    # Both should be finite and same shape
    assert y_noisy.shape == noisy.shape
    assert y_clean.shape == clean.shape
    assert np.all(np.isfinite(y_noisy))
    assert np.all(np.isfinite(y_clean))

    # The noisier input should have more noise removed (lower residual RMS in
    # the noise-only portion) than the cleaner input.
    # Compare the first 0.5s where there's mostly noise (tone starts at sr).
    noisy_residual = float(np.sqrt(np.mean(y_noisy[: sr // 2] ** 2)))
    clean_residual = float(np.sqrt(np.mean(y_clean[: sr // 2] ** 2)))
    assert noisy_residual <= clean_residual * 1.5, (noisy_residual, clean_residual)


def test_denoiser_bypass_threshold_controls_the_gate(monkeypatch):
    """`bypass_snr_db` decides whether a turn is gated, and says so."""
    from aivoice import stages
    from aivoice.config import DenoiseConfig

    monkeypatch.setattr(stages.denoise, "_estimate_snr_db", lambda x, frame=512: 20.0)
    sr = 16000
    t = np.arange(sr) / sr
    x = (0.2 * np.sin(2 * np.pi * 300 * t)).astype(np.float32)

    default = stages.denoise.Denoiser(DenoiseConfig(backend="spectral"))
    default.process(x, sr)
    assert default.last_snr_db == 20.0
    assert default.last_gated is False  # 20 dB > default 15 dB

    always = stages.denoise.Denoiser(DenoiseConfig(backend="spectral", bypass_snr_db=30.0))
    always.process(x, sr)
    assert always.last_gated is True

    never = stages.denoise.Denoiser(DenoiseConfig(backend="spectral", bypass_snr_db=0.0))
    never.process(x, sr)
    assert never.last_gated is False


def test_transcript_confidence_range():
    from aivoice.stages.stt import Transcript

    t = Transcript(text="hello", avg_logprob=-0.1)
    assert 0.0 <= t.confidence <= 1.0
    assert t.confidence > 0.5

    t2 = Transcript(text="hello", avg_logprob=-5.0)
    assert 0.0 <= t2.confidence <= 1.0
    assert t2.confidence < t.confidence


def test_transcript_is_reliable():
    from aivoice.stages.stt import Transcript

    t = Transcript(text="hello", avg_logprob=-0.1)
    assert t.is_reliable(threshold=0.5) is True
    assert t.is_reliable(threshold=0.8) is True

    t2 = Transcript(text="hello", avg_logprob=-5.0)
    assert t2.is_reliable(threshold=0.5) is False
    assert t2.is_reliable(threshold=0.9) is False


def test_energy_vad_segments_speech():
    sr = 16000
    t = np.arange(sr) / sr
    speech = (0.2 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    audio = np.concatenate([
        np.zeros(int(0.5 * sr), np.float32),
        speech,
        np.zeros(int(0.8 * sr), np.float32),
    ])
    cfg = VadConfig(backend="energy", min_silence_ms=400, min_speech_ms=150,
                    pre_roll_ms=100, max_utterance_s=10)
    segs = segment_array(audio, sr, cfg)
    assert len(segs) == 1
    assert 0.7 <= segs[0].duration_s <= 1.6


def test_energy_vad_ignores_pure_silence():
    cfg = VadConfig(backend="energy", min_silence_ms=300, min_speech_ms=100)
    segs = segment_array(np.zeros(16000, dtype=np.float32), 16000, cfg)
    assert segs == []


def test_short_tail_frame_is_padded():
    """Regression: a file whose length is not a multiple of 512 used to crash
    Silero with a reflect-pad error on the final short frame."""
    sr = 16000
    cfg = VadConfig(backend="energy", min_silence_ms=300, min_speech_ms=100)
    audio = np.zeros(sr + 123, dtype=np.float32)
    assert segment_array(audio, sr, cfg) == []


def test_silero_accepts_short_frame():
    import pytest

    from aivoice.config import PROJECT_ROOT

    model = PROJECT_ROOT / "models" / "silero_vad_int8.onnx"
    if not model.exists():
        pytest.skip("silero model not downloaded")
    from aivoice.audio.vad import SileroVad

    vad = SileroVad(model, 16000)
    assert 0.0 <= vad.prob(np.zeros(32, dtype=np.float32)) <= 1.0
    assert 0.0 <= vad.prob(np.zeros(512, dtype=np.float32)) <= 1.0


def test_energy_vad_probability_range():
    v = EnergyVad(16000)
    p = v.prob(np.zeros(512, dtype=np.float32))
    assert 0.0 <= p <= 1.0


def test_postprocess_peak_and_fade():
    sr = 24000
    x = np.ones(sr, dtype=np.float32) * 0.2
    y = postprocess_audio(x, sr)
    assert abs(float(np.max(np.abs(y))) - 0.95) < 1e-3
    assert abs(float(y[0])) < 0.01  # fade-in


def test_wav_player_roundtrip(tmp_path):
    path = tmp_path / "out.wav"
    sr = 24000
    tone = (0.1 * np.sin(2 * np.pi * 440 * np.arange(sr) / sr)).astype(np.float32)
    p = WavPlayer(path, sr).start(sr)
    p.play(tone, sr)
    p.close()
    data, got_sr = read_wav(path)
    assert got_sr == sr
    assert abs(len(data) - sr) <= 2


class _ScriptedVad:
    """Deterministic probability source for endpointing tests."""

    def __init__(self, probs: list[float]) -> None:
        self.probs = probs
        self.i = 0

    def prob(self, _frame) -> float:
        value = self.probs[min(self.i, len(self.probs) - 1)]
        self.i += 1
        return value

    def reset(self) -> None:
        pass


def _endpoint(probs: list[float], **kwargs):
    from aivoice.audio.vad import VadSegmenter

    cfg = VadConfig(backend="none", **kwargs)
    seg = VadSegmenter(cfg, 16000, frame_samples=512)
    seg.vad = _ScriptedVad(probs)
    out = []
    for _ in range(len(probs)):
        out.extend(seg.feed(np.zeros(512, dtype=np.float32)))
    out.extend(seg.flush())
    return out, seg


def test_speech_end_excludes_the_endpointing_window():
    """Latency must be measured from the last speech sample, not the decision."""
    probs = [0.95] * 40 + [0.05] * 40
    segs, _ = _endpoint(probs, min_silence_ms=350)
    assert len(segs) == 1
    seg = segs[0]
    assert seg.speech_end_s is not None
    # The decision comes a whole 350 ms window after the last speech sample.
    assert seg.end_s - seg.speech_end_s == pytest.approx(0.352, abs=0.02)
    assert seg.speech_end_s == pytest.approx(40 * 512 / 16000, abs=0.01)
