from __future__ import annotations

from pathlib import Path

import numpy as np

from aivoice.audio.io import WavPlayer, write_wav
from aivoice.config import Config
from aivoice.pipeline import Pipeline
from aivoice.stages.stt import Transcript


def _pipeline(**overrides) -> Pipeline:
    cfg = Config()
    cfg.llm.enabled = False
    for key, value in overrides.items():
        section, _, name = key.partition(".")
        setattr(getattr(cfg, section), name, value)
    pipe = Pipeline(cfg)
    pipe.prepare = lambda *a, **k: pipe  # type: ignore[method-assign]
    return pipe


def _speech_wav(path: Path, seconds: float = 1.0) -> Path:
    samples = (np.sin(np.arange(int(16000 * seconds)) * 0.05) * 0.1).astype(np.float32)
    write_wav(path, samples, 16000)
    return path


def test_prepare_is_idempotent_and_can_add_the_llm_later() -> None:
    cfg = Config()
    pipe = Pipeline(cfg)
    calls: list[str] = []
    for name in ("transcriber", "synthesizer", "rewriter", "denoiser"):
        stage = getattr(pipe, name)
        stage.load = lambda name=name: calls.append(f"{name}.load")  # type: ignore[method-assign]
        stage.warmup = lambda *a, name=name, **k: calls.append(f"{name}.warmup")  # type: ignore[method-assign]

    pipe.prepare(load_llm=False)
    first = list(calls)
    assert "transcriber.load" in first
    assert "rewriter.load" not in first

    pipe.prepare(load_llm=False)
    assert calls == first, "a warm pipeline reloaded and re-warmed every stage"

    pipe.prepare()
    assert calls.count("rewriter.load") == 1
    assert calls.count("transcriber.load") == 1


def test_process_file_stubs_speech_and_writes_output(tmp_path: Path) -> None:
    pipe = _pipeline()
    pipe.transcriber.transcribe = lambda *a, **k: Transcript("hello there friend")  # type: ignore[method-assign]
    pipe.synthesizer.synthesize = lambda *a, **k: (  # type: ignore[method-assign]
        np.zeros(1600, dtype=np.float32),
        22050,
    )
    out = tmp_path / "out.wav"

    result = pipe.process_file(_speech_wav(tmp_path / "in.wav"), out, use_vad=False)

    assert result.transcript == "hello there friend"
    assert result.output_text
    assert result.segments == 1
    assert Path(result.output_wav) == out
    assert out.exists() and out.stat().st_size > 0


def test_process_file_drops_filler_only_audio(tmp_path: Path) -> None:
    pipe = _pipeline()
    pipe.transcriber.transcribe = lambda *a, **k: Transcript("um")  # type: ignore[method-assign]
    pipe.synthesizer.synthesize = lambda *a, **k: (np.zeros(0, dtype=np.float32), 22050)  # type: ignore[method-assign]

    result = pipe.process_file(_speech_wav(tmp_path / "in.wav"), tmp_path / "o.wav", use_vad=False)

    assert result.action == "drop"
    assert result.output_text == ""


def test_process_file_rewrites_when_llm_is_enabled(tmp_path: Path) -> None:
    pipe = _pipeline()
    pipe.cfg.llm.enabled = True
    pipe.transcriber.transcribe = lambda *a, **k: Transcript(  # type: ignore[method-assign]
        "i has went to the market"
    )
    pipe.rewriter.rewrite = lambda text, mode="rewrite": (  # type: ignore[method-assign]
        "I have gone to the market."
    )
    pipe.synthesizer.synthesize = lambda *a, **k: (  # type: ignore[method-assign]
        np.zeros(1600, dtype=np.float32),
        22050,
    )

    result = pipe.process_file(_speech_wav(tmp_path / "in.wav"), tmp_path / "o.wav", use_vad=False)

    assert result.action == "rewrite"
    assert result.output_text.startswith("I have gone")


def test_process_file_speaks_the_transcript_when_the_llm_is_down(tmp_path: Path) -> None:
    """A missing or crashed LLM must not drop the turn."""
    from aivoice.errors import ModelMissingError

    pipe = _pipeline()
    pipe.cfg.llm.enabled = True
    pipe.transcriber.transcribe = lambda *a, **k: Transcript(  # type: ignore[method-assign]
        "i has went to the market"
    )

    def fail(*a, **k):
        raise ModelMissingError("LLM model is missing", hint="run `aivoice download`")

    pipe.rewriter.rewrite = fail  # type: ignore[method-assign]
    pipe.synthesizer.synthesize = lambda *a, **k: (  # type: ignore[method-assign]
        np.zeros(1600, dtype=np.float32),
        22050,
    )

    result = pipe.process_file(_speech_wav(tmp_path / "in.wav"), tmp_path / "o.wav", use_vad=False)

    assert result.action == "rewrite"
    assert result.output_text == result.corrected
    assert "llm-unavailable" in result.reason
    assert Path(result.output_wav).stat().st_size > 44


def test_stop_transcribes_the_utterance_still_in_progress(tmp_path: Path) -> None:
    """The last thing the user said must survive shutdown.

    With ``vad.backend=none`` every frame is speech, so the utterance only ends
    on flush. That is the shutdown path that used to race: the flushed segment
    was queued after STT had already exited and was silently dropped.
    """
    cfg = Config()
    cfg.llm.enabled = False
    cfg.vad.backend = "none"
    cfg.runtime.print_transcript = False
    cfg.runtime.auto_profile = False
    cfg.runtime.status_cue = "none"
    pipe = Pipeline(cfg)
    pipe.prepare = lambda *a, **k: pipe  # type: ignore[method-assign]
    heard: list[int] = []

    def fake_transcribe(audio, sample_rate):
        heard.append(len(audio))
        return Transcript("last words")

    pipe.transcriber.transcribe = fake_transcribe  # type: ignore[method-assign]
    spoken: list[str] = []

    def fake_synthesize(text, **kwargs):
        spoken.append(text)
        return np.zeros(1600, dtype=np.float32), 22050

    pipe.synthesizer.synthesize = fake_synthesize  # type: ignore[method-assign]

    class _Capture:
        def start(self):
            return self

        def stop(self) -> None:
            return None

    player = WavPlayer(tmp_path / "out.wav", 24000).start(24000)
    pipe.start(capture=_Capture(), player=player)
    audio = (np.random.default_rng(1).standard_normal(16000) * 0.08).astype(np.float32)
    for i in range(0, len(audio), 512):
        pipe.feed_frame(audio[i : i + 512])
    pipe.stop()

    assert heard, "the utterance in progress was dropped at stop"
    assert heard[0] >= 8000, heard
    # It must also reach TTS: transcribing the tail but never speaking it left
    # the e2e latency metric empty and the last turn silent.
    assert spoken, "the utterance in progress was never spoken"


def test_generation_counter_invalidates_stale_work() -> None:
    pipe = _pipeline()
    assert pipe._is_stale(0) is False
    with pipe._gen_lock:
        pipe._gen += 1
    assert pipe._is_stale(0) is True
    assert pipe._is_stale(1) is False


def test_passthrough_and_translate_modes_are_config_driven() -> None:
    cfg = Config()
    cfg.runtime.mode = "translate"
    cfg.llm.target_language = "Urdu"
    pipe = Pipeline(cfg)
    assert pipe.cfg.runtime.mode == "translate"
    assert pipe.cfg.llm.target_language == "Urdu"


def test_skip_path_emits_one_job_per_clause_so_tts_starts_early() -> None:
    from aivoice.pipeline import TextJob

    pipe = _pipeline()
    pipe.cfg.llm.enabled = False
    text = (
        "The quarterly review is scheduled for Tuesday at four thirty. "
        "Please bring the corrected figures and the customer contract. "
        "We will walk through the deployment plan and the rollback steps."
    )
    pipe._emit_chunks(TextJob(1, text, 0, 0.0), text, source="skip")
    chunks = []
    while not pipe._tts_q.empty():
        chunks.append(pipe._tts_q.get_nowait().text)
    assert len(chunks) >= 2, chunks
    assert chunks[0].endswith("thirty."), chunks[0]
    assert " ".join(chunks).replace("  ", " ") == text.replace("  ", " ")


def test_frame_buffer_is_preallocated_and_preserves_samples() -> None:
    pipe = _pipeline()
    audio = np.arange(512 * 5, dtype=np.float32) / 1000.0
    for i in range(0, len(audio), 512):
        pipe._push_frame(audio[i : i + 512])
    assert pipe._frame_fill == len(audio)
    assert np.array_equal(pipe._frame_buf[: len(audio)], audio)
    # The buffer is reused, not reallocated per block.
    assert pipe._frame_buf.size >= 2 * 512


def test_passthrough_routes_audio_without_loading_stt_or_tts() -> None:
    cfg = Config()
    cfg.runtime.mode = "passthrough"
    pipe = Pipeline(cfg)
    loaded: list[str] = []
    pipe.transcriber.load = lambda: loaded.append("stt")  # type: ignore[method-assign]
    pipe.synthesizer.load = lambda: loaded.append("tts")  # type: ignore[method-assign]
    played: list[int] = []

    class _Capture:
        on_frame = None

        def start(self):
            return self

        def stop(self) -> None:
            return None

    class _Player:
        playing = False

        def play(self, audio, sample_rate, **kwargs):
            played.append(len(audio))

        def stop(self) -> None:
            return None

        def close(self) -> None:
            return None

    capture, player = _Capture(), _Player()
    pipe.start(capture=capture, player=player)
    assert capture.on_frame is not None
    capture.on_frame(np.zeros(512, dtype=np.float32))
    pipe.stop()

    assert loaded == [], "passthrough must not load STT or TTS"
    assert played == [512]


def test_first_audio_to_submit_is_recorded_once_per_utterance() -> None:
    """Clause-level jobs share one turn: the submit cost is paid once."""
    from aivoice.pipeline import _END, TextJob

    pipe = _pipeline()
    recorded: list[str] = []
    original = pipe.metrics.record

    def spy(name, value, *args, **kwargs):
        recorded.append(name)
        return original(name, value, *args, **kwargs)

    pipe.metrics.record = spy  # type: ignore[method-assign]
    pipe.synthesizer.synthesize = lambda *a, **k: (  # type: ignore[method-assign]
        np.zeros(512, dtype=np.float32),
        22050,
    )

    class _Player:
        playing = False

        def play(self, audio, sample_rate, **kwargs):
            return None

        def stop(self) -> None:
            return None

        def close(self) -> None:
            return None

    pipe.player = _Player()
    pipe._stop.set()
    pipe._llm_done.set()
    for text in ("First clause here.", "Second clause here.", "Third one."):
        pipe._tts_q.put(TextJob(7, text, 0, 0.0, "skip"))
    pipe._tts_q.put(_END)
    pipe._tts_worker()

    assert recorded.count("e2e_first_audio_ms") == 1, recorded
    assert recorded.count("first_audio_to_submit_ms") == 1, recorded
