from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from aivoice.audio.reliability import mix_snr
from aivoice.audio.wer_corpus import (
    NOISE_KINDS,
    SNR_LEVELS,
    CorpusMissingError,
    corpus_wer,
    deterministic_noise,
    edit_ops,
    load_corpus,
    measure_snr_db,
    read_utterance,
)


def _wav(path: Path, *, seconds: float = 0.5, seed: int = 1) -> None:
    rng = np.random.default_rng(seed)
    n = int(16000 * seconds)
    t = np.arange(n) / 16000.0
    audio = 0.2 * np.sin(2 * math.pi * 220.0 * t) + 0.01 * rng.normal(size=n)
    sf.write(path, audio.astype(np.float32), 16000, subtype="PCM_16")


def _corpus(root: Path, *, references: dict[str, str] | None = None) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    references = references or {"a-0001": "the quick brown fox", "a-0002": "hello world"}
    utterances = []
    for i, (uid, text) in enumerate(references.items()):
        wav = f"{uid}.wav"
        _wav(root / wav, seed=i + 1)
        utterances.append({"id": uid, "wav": wav, "reference": text, "speaker": "a"})
    (root / "manifest.json").write_text(
        json.dumps(
            {
                "source": "test",
                "licence": "CC BY 4.0",
                "citation": "test",
                "utterances": utterances,
            }
        ),
        encoding="utf-8",
    )
    return root


def test_snr_levels_are_the_fixed_sweep() -> None:
    assert SNR_LEVELS == (-10.0, -5.0, 0.0, 5.0, 10.0, 15.0, 20.0)


def test_corpus_loads_real_references(tmp_path: Path) -> None:
    root = _corpus(tmp_path / "corpus")

    manifest = load_corpus(root)

    assert [u.reference for u in manifest.utterances] == [
        "the quick brown fox",
        "hello world",
    ]
    assert manifest.licence == "CC BY 4.0"
    audio, sr = read_utterance(root, manifest.utterances[0])
    assert sr == 16000
    assert audio.size > 0


def test_missing_corpus_is_an_error_not_a_fallback(tmp_path: Path) -> None:
    with pytest.raises(CorpusMissingError) as excinfo:
        load_corpus(tmp_path / "absent")
    assert "fetch_wer_corpus" in str(excinfo.value)


def test_an_utterance_without_a_reference_is_refused(tmp_path: Path) -> None:
    root = _corpus(tmp_path / "corpus")
    data = json.loads((root / "manifest.json").read_text())
    data["utterances"][0]["reference"] = ""
    (root / "manifest.json").write_text(json.dumps(data))

    with pytest.raises(CorpusMissingError) as excinfo:
        load_corpus(root)
    assert "no reference transcript" in str(excinfo.value)


def test_edit_ops_counts_substitutions_deletions_insertions() -> None:
    assert edit_ops("a b c", "a b c")["errors"] == 0
    subs = edit_ops("the quick fox", "the slow fox")
    assert (subs["substitutions"], subs["deletions"], subs["insertions"]) == (1, 0, 0)
    dels = edit_ops("the quick brown fox", "the quick fox")
    assert (dels["deletions"], dels["insertions"]) == (1, 0)
    assert dels["reference_words"] == 4
    inss = edit_ops("the fox", "the quick brown fox")
    assert (inss["deletions"], inss["insertions"]) == (0, 2)
    assert inss["distance"] == inss["errors"]


def test_corpus_wer_weights_by_reference_word_count() -> None:
    long_ref = {"reference_words": 10, "errors": 5}
    short_ref = {"reference_words": 1, "errors": 0}

    assert corpus_wer([long_ref, short_ref]) == pytest.approx(5 / 11)


def test_deterministic_noise_is_reproducible() -> None:
    first = deterministic_noise(1600)
    second = deterministic_noise(1600)
    assert np.array_equal(first, second)
    assert not np.array_equal(first, deterministic_noise(1600, seed=7))


def test_mixed_noise_lands_on_the_requested_snr() -> None:
    # A low level keeps the mixer's 0.99 peak cap out of the way: clipping the
    # sum would change the ratio this test measures.
    speech = 0.02 * deterministic_noise(16000, seed=1)
    noise = deterministic_noise(16000, seed=2)
    for target in SNR_LEVELS:
        mixed = mix_snr(speech, noise, target)
        measured = measure_snr_db(speech, mixed - speech)
        assert measured == pytest.approx(target, abs=0.5)


def test_normalize_keeps_non_latin_words() -> None:
    """An Urdu reference used to normalise to nothing, so WER read 0.0."""
    from aivoice.audio.noizeus import normalize

    tokens = normalize("بڑا پیارا شیر ہے")
    assert tokens == ["بڑا", "پیارا", "شیر", "ہے"]
    ref = "بڑا پیارا شیر ہے"
    hyp = "بڑا پیارا شیر ہیں"
    assert edit_ops(ref, hyp)["errors"] == 1
    assert edit_ops(ref, hyp)["reference_words"] == 4


def test_noise_kinds_are_seeded_and_distinct() -> None:
    """Each noise spectrum is reproducible, unit-RMS and not another one."""
    signals = {kind: deterministic_noise(16000, seed=3, kind=kind) for kind in NOISE_KINDS}
    for kind, signal in signals.items():
        again = deterministic_noise(16000, seed=3, kind=kind)
        assert np.array_equal(signal, again), f"{kind} is not seeded"
        rms = float(np.sqrt(np.mean(signal * signal)))
        assert rms == pytest.approx(1.0, abs=1e-3), (kind, rms)
    assert not np.array_equal(signals["white"], signals["pink"])
    assert not np.array_equal(signals["pink"], signals["babble"])
    with pytest.raises(ValueError):
        deterministic_noise(160, kind="nope")


def test_benchmark_script_refuses_a_missing_model() -> None:
    """No weights means an error, never a synthetic transcript."""
    import importlib.util
    import sys

    path = Path(__file__).resolve().parents[1] / "scripts" / "bench_wer_corpus.py"
    spec = importlib.util.spec_from_file_location("bench_wer_corpus", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

    with pytest.raises(SystemExit) as excinfo:
        module._resolve_model(str(Path(__file__).parent / "missing-model"))
    assert "no real Whisper weights" in str(excinfo.value)
