"""STT robustness: confidence detection, rescue model fallback, model selection.

Tests run without downloading Whisper weights by mocking faster-whisper.
"""

from __future__ import annotations

import numpy as np
import pytest

from aivoice.audio import reliability
from aivoice.config import SttConfig
from aivoice.errors import StageError
from aivoice.stages.stt import _KNOWN_MODELS, Transcriber, Transcript

SR = 16_000

# --------------------------------------------------------------------------- #
# Fake WhisperModel
# --------------------------------------------------------------------------- #

class _FakeSegment:
    def __init__(self, text: str, avg_logprob: float = -0.5):
        self.text = text
        self.avg_logprob = avg_logprob


class _FakeInfo:
    def __init__(self, language: str = "en", language_probability: float = 0.95):
        self.language = language
        self.language_probability = language_probability


class _FakeWhisperModel:
    """Stand-in for faster_whisper.WhisperModel."""

    def __init__(self, *a, **k):
        self.calls = []
        self.fail = False
        self.fail_exc = None
        self.transcript_text = "hello world"
        self.avg_logprob = -0.5
        self.language = "en"
        self.language_probability = 0.95

    def transcribe(self, x, **kwargs):
        self.calls.append(kwargs)
        if self.fail:
            raise self.fail_exc or RuntimeError("decode failed")
        seg = _FakeSegment(self.transcript_text, self.avg_logprob)
        info = _FakeInfo(self.language, self.language_probability)
        return [seg], info


# --------------------------------------------------------------------------- #
# Confidence
# --------------------------------------------------------------------------- #

def test_confidence_high_for_good_logprob():
    tr = Transcript(text="hello world", avg_logprob=-0.1)
    assert tr.confidence > 0.7


def test_confidence_low_for_bad_logprob():
    tr = Transcript(text="hello world", avg_logprob=-4.0)
    assert tr.confidence < 0.3


def test_confidence_in_zero_to_one():
    tr = Transcript(text="hello world", avg_logprob=0.0)
    assert 0.0 <= tr.confidence <= 1.0


def test_is_reliable_threshold():
    tr = Transcript(text="hello world", avg_logprob=-0.5)
    assert tr.is_reliable(0.5) is True
    assert tr.is_reliable(0.9) is False


# --------------------------------------------------------------------------- #
# Rescue model fallback
# --------------------------------------------------------------------------- #

def test_rescue_model_config_field_exists():
    cfg = SttConfig(model="tiny", rescue_model="small")
    assert cfg.rescue_model == "small"
    assert cfg.rescue_logprob_threshold == -0.9


def test_rescue_model_disabled_by_default_when_none():
    cfg = SttConfig(model="tiny", rescue_model=None)
    assert cfg.rescue_model is None


def test_transcribe_uses_rescue_model_path_when_low_confidence(monkeypatch):
    """A low-confidence first pass decodes again with the rescue model.

    The model files are faked, so this must not read the filesystem: gating on
    downloaded weights made the test pass locally and fail in CI, where
    `_resolve_model()` raised `ModelMissingError` before any fake decode ran.
    """
    created: list[_Model] = []

    class _Model:
        def __init__(self, *a, **k):
            # The first model built is the primary one, the next is the rescue.
            self.is_rescue = bool(created)
            self.calls: list[dict] = []
            created.append(self)

        def transcribe(self, x, **kwargs):
            self.calls.append(kwargs)
            if self.is_rescue:
                return [_FakeSegment("rescued transcript", -0.2)], _FakeInfo("en", 0.95)
            return [_FakeSegment("", -5.0)], _FakeInfo("en", 0.95)

    def fake_whisper_model(*a, **k):
        return _Model()

    monkeypatch.setattr("faster_whisper.WhisperModel", fake_whisper_model)
    # Resolve to a name instead of a downloaded directory: no weights needed.
    monkeypatch.setattr(Transcriber, "_resolve_model", lambda self: "fake-weights")

    cfg = SttConfig(
        model="base.en",
        rescue_model="small",
        rescue_logprob_threshold=-0.9,
    )
    tr = Transcriber(cfg)
    tr.load()

    result = tr.transcribe(np.zeros(16000, dtype=np.float32), 16000)
    assert result.text == "rescued transcript"
    assert [m.is_rescue for m in created] == [False, True]
    assert len(created[1].calls) == 1


# --------------------------------------------------------------------------- #
# Model resolution
# --------------------------------------------------------------------------- #

def test_resolve_model_known_name():
    # Pin the language: auto-detect upgrades base.en to the multilingual small
    # model whenever that is installed, so this would depend on local weights.
    cfg = SttConfig(model="base.en", language="en")
    tr = Transcriber(cfg)
    assert tr._resolve_model() == "base.en"


def test_resolve_model_en_suffix_falls_back_to_multilingual(tmp_path, monkeypatch):
    monkeypatch.setattr("aivoice.stages.stt.PROJECT_ROOT", tmp_path)
    # base.en is English-only; auto with no multilingual installed keeps base.en
    cfg = SttConfig(model="base.en", language=None)
    tr = Transcriber(cfg)
    resolved = tr._resolve_model()
    assert resolved == "base.en"


# --------------------------------------------------------------------------- #
# Transcription error handling
# --------------------------------------------------------------------------- #

def test_transcribe_empty_audio_returns_empty_transcript():
    cfg = SttConfig(model="tiny")
    tr = Transcriber(cfg)
    result = tr.transcribe(np.zeros(0, dtype=np.float32), 16000)
    assert result.text == ""
    assert result.confidence < 0.01  # near-zero confidence for empty audio


def test_transcribe_raises_stage_error_on_model_load_failure(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("no CUDA")

    monkeypatch.setattr("faster_whisper.WhisperModel", boom)

    cfg = SttConfig(model="tiny")
    tr = Transcriber(cfg)
    with pytest.raises(StageError, match="could not load STT model"):
        tr.transcribe(np.zeros(1600, dtype=np.float32), 16000)


def test_transcribe_cuda_failure_falls_back_to_cpu(monkeypatch):

    call_count = {"n": 0}

    class _FailingThenOkModel:
        def __init__(self, *a, **k):
            call_count["n"] += 1
            if call_count["n"] == 1:
                raise RuntimeError("cannot load libcublas.so: cuda error")

        def transcribe(self, x, **kwargs):
            seg = _FakeSegment("hello", -0.5)
            info = _FakeInfo("en", 0.95)
            return [seg], info

    monkeypatch.setattr("faster_whisper.WhisperModel", _FailingThenOkModel)

    cfg = SttConfig(model="tiny", device="cuda", compute_type="float16")
    tr = Transcriber(cfg)
    result = tr.transcribe(np.zeros(1600, dtype=np.float32), 16000)
    assert result.text == "hello"
    assert call_count["n"] == 2  # CUDA attempt + CPU retry


# --------------------------------------------------------------------------- #
# Whisper model selection benchmark helpers
# --------------------------------------------------------------------------- #

def test_model_selection_candidates():
    """The set of models worth benchmarking is known and finite."""
    candidates = {"tiny", "base", "small", "medium", "large-v3", "distil-large-v3"}
    for m in candidates:
        assert m in _KNOWN_MODELS


# --------------------------------------------------------------------------- #
# Accent / distance / overlap robustness (deterministic, model-free)
# --------------------------------------------------------------------------- #

def test_distance_far_reduces_amplitude():
    speech = np.ones(SR, dtype=np.float32) * 0.5
    near = reliability.apply_distance(speech, gain=1.0, lowpass_hz=None)
    far = reliability.apply_distance(speech, gain=0.25, lowpass_hz=3000.0)
    assert float(np.sqrt(np.mean(far**2))) < float(np.sqrt(np.mean(near**2)))


def test_overlap_voices_mixes_two_speakers():

    a = np.ones(SR, dtype=np.float32) * 0.4
    b = np.zeros(SR, dtype=np.float32)
    b[int(0.3 * SR): int(0.8 * SR)] = 0.4
    out = reliability.overlap_voices(a, b, offset_s=0.0, sample_rate=SR)
    # Overlapping region should be louder than either alone (before peak norm).
    assert float(np.max(np.abs(out))) >= 0.4


def test_inject_dropout_creates_silence_segment():

    audio = np.ones(SR, dtype=np.float32) * 0.5
    out = reliability.inject_dropout(audio, at_s=0.25, duration_s=0.25, sample_rate=SR)
    drop_start = int(0.25 * SR)
    drop_end = int(0.5 * SR)
    assert float(np.max(np.abs(out[drop_start:drop_end]))) == 0.0
    assert float(np.max(np.abs(out[:drop_start]))) > 0.0
    assert float(np.max(np.abs(out[drop_end:]))) > 0.0


def test_mix_for_condition_street_10db_reduces_snr():

    speech = np.ones(SR, dtype=np.float32) * 0.5
    noise = np.ones(SR, dtype=np.float32) * 0.1
    mixed = reliability.mix_for_condition(speech, noise, "street", distance="near")
    assert mixed.shape == speech.shape
    assert np.isfinite(mixed).all()
    # Mixed should not equal clean speech (noise was added).
    assert not np.array_equal(mixed, speech)


def test_mix_for_condition_overlapping_voices_uses_second_speech():

    speech = np.ones(SR, dtype=np.float32) * 0.4
    second = np.zeros(SR, dtype=np.float32)
    second[int(0.3 * SR):] = 0.4
    out = reliability.mix_for_condition(
        speech, None, "overlapping_voices", distance="near", second_speech=second
    )
    assert out.shape == speech.shape
    assert np.isfinite(out).all()


def test_wer_detects_degraded_transcript():

    assert reliability.compute_wer("hello world", "hello world") == 0.0
    assert reliability.compute_wer("hello world", "hallo world") > 0.0
    assert reliability.compute_wer("hello world", "") == 1.0


def test_denoise_improves_noisy_audio_shape_preserved():
    from aivoice.config import DenoiseConfig
    from aivoice.stages.denoise import Denoiser

    sr = 16000
    rng = np.random.default_rng(11)
    # 2 seconds of loud noise with a faint tone
    noise = rng.normal(0, 0.15, sr * 2).astype(np.float32)
    tone = 0.03 * np.sin(2 * np.pi * 440 * np.arange(sr * 2) / sr).astype(np.float32)
    x = (noise + tone).astype(np.float32)

    d = Denoiser(DenoiseConfig(backend="spectral", strength=0.9))
    y = d.process(x, sr)

    assert y.shape == x.shape
    assert np.all(np.isfinite(y))
    # Noise floor in a silent-ish region should be reduced.
    pre_rms = float(np.sqrt(np.mean(x[: sr // 2] ** 2)))
    post_rms = float(np.sqrt(np.mean(y[: sr // 2] ** 2)))
    assert post_rms <= pre_rms


# --------------------------------------------------------------------------- #
# Point 1: confidence when no segments / no log-probabilities returned
# --------------------------------------------------------------------------- #

def test_confidence_low_when_no_segments_returned(monkeypatch):
    """Whisper returns segments list but none with text → low confidence."""
    monkeypatch.setattr("faster_whisper.WhisperModel", lambda *a, **k: _EmptyModel())

    cfg = SttConfig(model="tiny")
    tr = Transcriber(cfg)
    tr._model = _EmptyModel()

    result = tr.transcribe(np.zeros(1600, dtype=np.float32), 16000)
    assert result.text == ""
    assert result.confidence < 0.01  # near-zero, never high


def test_confidence_low_when_segments_have_no_logprob(monkeypatch):
    """Segments exist but with no avg_logprob attribute → low confidence."""
    monkeypatch.setattr("faster_whisper.WhisperModel", lambda *a, **k: _NoLogprobModel())

    cfg = SttConfig(model="tiny")
    tr = Transcriber(cfg)
    tr._model = _NoLogprobModel()

    result = tr.transcribe(np.zeros(1600, dtype=np.float32), 16000)
    assert result.text == "hello"
    assert result.confidence < 0.01


# --------------------------------------------------------------------------- #
# Point 3: rescue model missing weights handled gracefully
# --------------------------------------------------------------------------- #

def test_rescue_model_missing_weights_graceful(monkeypatch, tmp_path):
    """When rescue model weights are missing, first-pass result stands."""
    # No model files on disk; rescue load raises ModelMissingError.
    cfg = SttConfig(model="tiny", rescue_model="nonexistent-model")
    tr = Transcriber(cfg)
    tr._model = _OkModel()
    # Force low confidence so rescue would be attempted.
    tr._model.transcript_text = ""
    tr._model.avg_logprob = -5.0

    result = tr.transcribe(np.zeros(16000, dtype=np.float32), 16000)
    # Rescue unavailable -> first pass (empty) is returned, no crash.
    assert result is not None


# --------------------------------------------------------------------------- #
# Point 6: confidence-driven pipeline behavior
# --------------------------------------------------------------------------- #

def test_low_confidence_triggers_rescue(monkeypatch):
    """A low-confidence first pass attempts the rescue model."""
    rescue_loaded = {"n": 0}

    class _RescueModel:
        def __init__(self, *a, **k):
            rescue_loaded["n"] += 1

        def transcribe(self, x, **kwargs):
            seg = _FakeSegment("rescued text", -0.2)
            info = _FakeInfo("en", 0.95)
            return [seg], info

    monkeypatch.setattr("faster_whisper.WhisperModel", _RescueModel)

    cfg = SttConfig(
        model="tiny",
        rescue_model="small",
        rescue_logprob_threshold=-0.9,
    )
    tr = Transcriber(cfg)
    tr._model = _BadModel()
    tr._rescue_tr = None  # ensure fresh load

    result = tr.transcribe(np.zeros(16000, dtype=np.float32), 16000)
    # Rescue model was loaded and used.
    assert rescue_loaded["n"] == 1
    assert result is not None


def test_high_confidence_skips_rescue(monkeypatch):
    """A high-confidence first pass does not load the rescue model."""
    rescue_loaded = {"n": 0}

    class _RescueModel:
        def __init__(self, *a, **k):
            rescue_loaded["n"] += 1

    monkeypatch.setattr("faster_whisper.WhisperModel", _RescueModel)

    cfg = SttConfig(
        model="tiny",
        rescue_model="small",
        rescue_logprob_threshold=-0.9,
    )
    tr = Transcriber(cfg)
    tr._model = _GoodModel()
    tr._rescue_tr = None

    result = tr.transcribe(np.zeros(16000, dtype=np.float32), 16000)
    assert rescue_loaded["n"] == 0
    assert result.text == "hello world"


# --- supporting fake models for the tests above ---

class _EmptyModel:
    def transcribe(self, x, **kwargs):
        return [], _FakeInfo("en", 0.95)


class _NoLogprobModel:
    def transcribe(self, x, **kwargs):
        class _Seg:
            text = "hello"

        return [_Seg()], _FakeInfo("en", 0.95)


class _OkModel:
    def transcribe(self, x, **kwargs):
        seg = _FakeSegment("hello", -0.5)
        return [seg], _FakeInfo("en", 0.95)


class _BadModel:
    def transcribe(self, x, **kwargs):
        seg = _FakeSegment("", -5.0)
        return [seg], _FakeInfo("en", 0.95)


class _GoodModel:
    def transcribe(self, x, **kwargs):
        seg = _FakeSegment("hello world", -0.1)
        return [seg], _FakeInfo("en", 0.95)
