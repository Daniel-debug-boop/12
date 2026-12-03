"""Real-model end-to-end regression suite (nightly, not on the PR path).

This is the only test file that runs the actual weights: Piper synthesises a
known sentence, faster-whisper transcribes it, the LLM rewrites it and the file
goes through the whole pipeline. It fails on two numbers, both configurable so
the gate can be tightened without editing code:

    AIVOICE_E2E_MAX_WER            word error rate budget (default 0.35)
    AIVOICE_E2E_MAX_MS             whole-file pipeline budget (default 20000)
    AIVOICE_E2E_MAX_TTS_P95_MS     synthesis latency budget (default 2500)

Every test is skipped unless the configured models are present, so the fast
pull request matrix never downloads 2.0 GB or depends on a network. The
nightly `.github/workflows/e2e.yml` job downloads them and runs `-m e2e`.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pytest

from aivoice.config import load_config
from aivoice.evaluation import word_error_rate
from aivoice.metrics import Metrics


def _engines_installed(cfg) -> bool:
    """True when the optional engines the configured stages import exist.

    Downloaded weights alone are not enough to run this suite: the engines live
    in extras, so a workspace with the weights and no `llama-cpp-python` or
    `piper-tts` used to fail here instead of skipping.
    """
    import importlib.util

    wanted = ["faster_whisper"]
    if cfg.llm.enabled:
        wanted.append("llama_cpp")
    if cfg.tts.backend == "piper":
        wanted.append("piper")
    elif cfg.tts.backend == "kokoro":
        wanted.append("kokoro_onnx")
    return all(importlib.util.find_spec(name) is not None for name in wanted)


def _configured_models_present() -> bool:
    """True when the models this suite uses exist, not every optional artifact.

    `models_present()` requires every download group (GPU-only turbo weights,
    optional voices, accent packs), so a desktop install with exactly the
    configured models used to skip the whole real-model suite. Only the files
    that the fixtures below load decide here.
    """
    try:
        cfg = load_config()
        paths = [cfg.stt.model, cfg.stt.rescue_model, cfg.vad.model_path]
        if cfg.llm.enabled:
            paths.append(cfg.llm.model_path)
        if cfg.tts.backend == "piper":
            paths += [cfg.tts.piper_model_path, cfg.tts.piper_config_path]
        elif cfg.tts.backend == "kokoro":
            paths += [cfg.tts.model_path, cfg.tts.voices_path]
        return all(cfg.resolve(path).exists() for path in paths if path) and _engines_installed(cfg)
    except Exception:  # noqa: BLE001 - a broken config should skip, not error
        return False


pytestmark = [
    pytest.mark.e2e,
    pytest.mark.skipif(
        not _configured_models_present(),
        reason="configured models or engines not installed; run `aivoice download` and the matching extras",
    ),
]

SENTENCE = "The quarterly review is scheduled for Tuesday at four thirty."
BROKEN = "i has went to the market yesterday and the price is 4500 rupees"
REPORT = Path("logs/e2e-report.json")


def _budget(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:  # a typo in CI must not silently disable the gate
        pytest.fail(f"{name} must be a number, got {os.environ.get(name)!r}")
        raise


MAX_WER = _budget("AIVOICE_E2E_MAX_WER", 0.35)
MAX_E2E_MS = _budget("AIVOICE_E2E_MAX_MS", 20_000)
MAX_TTS_P95_MS = _budget("AIVOICE_E2E_MAX_TTS_P95_MS", 2_500)


def _report(section: str, **values: object) -> None:
    """Append a measurement block for the CI artifact; never fail on IO."""
    try:
        REPORT.parent.mkdir(parents=True, exist_ok=True)
        data = json.loads(REPORT.read_text(encoding="utf-8")) if REPORT.exists() else {}
        data[section] = {**values, "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        REPORT.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
    except OSError:
        pass


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def synth(cfg):
    from aivoice.stages.tts import Synthesizer

    tts = Synthesizer(cfg.tts)
    tts.load()
    return tts


@pytest.fixture(scope="module")
def transcriber(cfg):
    from aivoice.stages.stt import Transcriber

    stt = Transcriber(cfg.stt)
    stt.load()
    stt.warmup()
    return stt


@pytest.fixture(scope="module")
def speech(tmp_path_factory, cfg, synth):
    """A real waveform synthesised once and reused by every test."""
    from aivoice.audio.io import write_wav

    y, sr = synth.synthesize(SENTENCE, profile=cfg.runtime.profile)
    path = tmp_path_factory.mktemp("e2e") / "speech.wav"
    write_wav(path, y, sr)
    return path, y, sr


def test_golden_sentence_survives_synthesis_and_transcription(transcriber, speech):
    """WER gate: a clean TTS->STT round trip must stay inside the budget."""
    from aivoice.audio.resample import resample

    path, y, sr = speech
    audio16 = resample(y, sr, 16000)
    started = time.perf_counter()
    result = transcriber.transcribe(audio16, 16000)
    elapsed_ms = (time.perf_counter() - started) * 1000
    wer = word_error_rate(SENTENCE, result.text)
    _report("round_trip", wer=wer, stt_ms=elapsed_ms, hypothesis=result.text)
    assert result.text.strip(), "the transcript was empty"
    assert wer <= MAX_WER, (
        f"WER {wer:.3f} exceeds the {MAX_WER:.3f} budget for {path.name}: "
        f"expected {SENTENCE!r}, got {result.text!r}"
    )


def test_full_pipeline_on_a_real_file_meets_the_latency_budget(cfg, speech):
    """Whole-file latency and fidelity, including the LLM rewrite and TTS."""
    from aivoice.pipeline import Pipeline

    path, _, _ = speech
    out = path.parent / "pipeline.wav"
    # `aivoice run` loads and warms every model before audio starts, so a live
    # turn never pays the cold start. Time that steady state here too; loading
    # would add the CPU model-load time (several seconds on a 2-core runner)
    # and fail the per-turn budget with startup cost instead of latency.
    pipe = Pipeline(cfg).prepare()
    started = time.perf_counter()
    result = pipe.process_file(path, out, use_vad=True)
    elapsed_ms = (time.perf_counter() - started) * 1000
    wer = word_error_rate(SENTENCE, result.output_text)
    _report(
        "pipeline",
        elapsed_ms=elapsed_ms,
        wer=wer,
        action=str(result.action),
        output_s=out.stat().st_size / 2 / 16000 if out.exists() else 0.0,
    )
    assert out.exists() and out.stat().st_size > 1_000, "the pipeline produced no audio"
    assert wer <= MAX_WER, f"pipeline output deviated: {result.output_text!r} (WER {wer:.3f})"
    assert elapsed_ms <= MAX_E2E_MS, (
        f"whole-file pipeline took {elapsed_ms:.0f} ms, budget {MAX_E2E_MS:.0f} ms"
    )


def test_synthesis_latency_percentile(cfg, synth):
    """TTS sits on the critical path: a regression here makes the product unusable."""
    metrics = Metrics()
    for _ in range(5):
        with metrics.timer("tts"):
            synth.synthesize("The review is on Tuesday at four thirty.", profile=cfg.runtime.profile)
    p95 = metrics.stats("tts").p95_ms
    _report("tts", p95_ms=p95, p50_ms=metrics.stats("tts").p50_ms)
    assert p95 <= MAX_TTS_P95_MS, f"TTS p95 {p95:.0f} ms exceeds the {MAX_TTS_P95_MS:.0f} ms budget"


def test_llm_rewrite_is_faithful_and_fast(cfg):
    """The rewrite must fix the sentence without dropping its facts."""
    from aivoice.evaluation import tokens
    from aivoice.stages.llm import Rewriter

    rewriter = Rewriter(cfg.llm)
    rewriter.load()
    rewriter.warmup()
    started = time.perf_counter()
    fixed = rewriter.rewrite(BROKEN)
    elapsed_ms = (time.perf_counter() - started) * 1000
    words = set(tokens(fixed))
    _report("llm", elapsed_ms=elapsed_ms, output=float(len(words)))
    assert "market" in words and "4500" in words, f"facts dropped: {fixed!r}"
    assert elapsed_ms <= MAX_E2E_MS, f"llm rewrite took {elapsed_ms:.0f} ms"
