#!/usr/bin/env python3
"""End-to-end pipeline scenarios: the ten stages, fourteen required cases.

Each scenario drives the real pipeline (capture framing is unit-tested; the file
path runs the same VAD, denoise, STT, glossary, fast-skip, LLM, chunker and
TTS stages) and records what it measured. There is no synthetic transcript
anywhere: speech is either a real corpus recording, noise mixed into one, or
audio synthesised by the configured Piper voice (labelled as such).

Every scenario prints ``PASS``, ``FAIL`` or ``SKIP`` with the reason. A skipped
scenario means this machine lacks the model, never that the check passed.

Run (weights and corpus stay outside the project, e.g. ``/tmp/aivoice-data``)::

    AIVOICE_ROOT=/tmp/aivoice-data python scripts/pipeline_checks.py --json logs/pipeline.json
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from aivoice.audio.reliability import current_rss_mb, peak_rss_mb
from aivoice.config import PROJECT_ROOT, load_config
from aivoice.pipeline import Pipeline

log = logging.getLogger("pipeline_checks")

CORPUS = PROJECT_ROOT / "content" / "wer_corpus"
URDU_CORPUS = PROJECT_ROOT / "content" / "wer_corpus_urdu"
MIXED_CORPUS = PROJECT_ROOT / "content" / "wer_corpus_mixed"
GOLDEN = "The price is 4500 rupees and delivery is tomorrow."
NAMES = "KlangPipe costs 4500 rupees and the demo is on 14 March at 9:30."


class Skip(Exception):
    """The scenario cannot run here: missing model, corpus or device."""


def _require(path: Path, hint: str) -> Path:
    if not path.exists():
        raise Skip(f"{path} is missing; {hint}")
    return path


def _load_corpus_audio(directory: Path, index: int = 0) -> tuple[np.ndarray, int, str]:
    from aivoice.audio.wer_corpus import load_corpus, read_utterance

    manifest = load_corpus(_require(directory, "fetch the real corpus first"))
    utt = manifest.utterances[min(index, len(manifest.utterances) - 1)]
    audio, sr = read_utterance(directory, utt)
    return audio, sr, utt.reference


def _tts(text: str, cfg: Any) -> tuple[np.ndarray, int]:
    """Synthesise English speech with the configured Piper voice."""
    from aivoice.stages.tts import Synthesizer

    synth = Synthesizer(cfg.tts)
    if not cfg.resolve(cfg.tts.piper_model_path).exists():
        raise Skip(f"Piper voice {cfg.tts.piper_model_path} is not downloaded")
    synth.load()
    audio, sr = synth.synthesize(text, profile=cfg.runtime.profile)
    return np.asarray(audio, dtype=np.float32), int(sr)


def _noise(n: int, *, seed: int = 5) -> np.ndarray:
    from aivoice.audio.wer_corpus import deterministic_noise

    return deterministic_noise(n, seed=seed, kind="babble")


def _require_models(cfg: Any) -> None:
    for name, path in (
        ("STT", cfg.stt.model),
        ("VAD", cfg.vad.model_path),
        ("Piper", cfg.tts.piper_model_path),
    ):
        if not cfg.resolve(path).exists():
            raise Skip(f"{name} model {path} is not downloaded")


class Checks:
    def __init__(self) -> None:
        self.cfg = load_config()
        self.pipeline = Pipeline(self.cfg)
        self.dir = Path("/tmp/aivoice-pipeline-checks")
        self.dir.mkdir(parents=True, exist_ok=True)
        self.rss_at_start = current_rss_mb()

    def _wav(self, name: str, audio: np.ndarray, sr: int) -> Path:
        import soundfile as sf

        path = self.dir / f"{name}.wav"
        sf.write(path, audio, sr, subtype="PCM_16")
        return path

    def _run(self, name: str, audio: np.ndarray, sr: int, *, lang: str | None = None) -> Any:
        src = self._wav(name, audio, sr)
        out = self.dir / f"{name}.reply.wav"
        t0 = time.perf_counter()
        result = self.pipeline.process_file(src, out, language=lang)
        elapsed = (time.perf_counter() - t0) * 1000.0
        return {
            "input_s": round(audio.size / sr, 2),
            "ms": round(elapsed, 1),
            "transcript": result.transcript,
            "corrected": result.corrected,
            "action": result.action,
            "output_text": result.output_text,
            "output_wav": result.output_wav,
            "output_bytes": Path(result.output_wav).stat().st_size if result.output_wav else 0,
            "segments": result.segments,
        }

    # -- scenarios ----------------------------------------------------- #

    def english_conversation(self) -> dict:
        audio, sr, reference = _load_corpus_audio(CORPUS)
        result = self._run("en", audio, sr)
        if not result["transcript"]:
            raise AssertionError("a real English clip produced no transcript")
        if not result["output_text"]:
            raise AssertionError("a transcribed English clip produced no reply text")
        if result["output_bytes"] <= 44:
            raise AssertionError("the reply WAV is empty")
        result["reference"] = reference
        return result

    def english_noise(self) -> dict:
        audio, sr, reference = _load_corpus_audio(CORPUS, index=1)
        noisy = audio + _noise(audio.size)
        result = self._run("en-noise", noisy, sr)
        result["reference"] = reference
        result["noise"] = "synthetic babble at 0 dB"
        if not result["transcript"]:
            raise AssertionError("noisy English produced no transcript")
        return result

    def quiet_and_loud(self) -> dict:
        audio, sr, _ = _load_corpus_audio(CORPUS, index=2)
        peak = float(np.max(np.abs(audio))) or 1.0
        quiet = (audio / peak * 0.03).astype(np.float32)  # about -30 dBFS
        out = {}
        for label, clip in (("quiet", quiet), ("loud", audio)):
            result = self._run(f"en-{label}", clip, sr)
            out[label] = {
                "transcript": result["transcript"],
                "output_text": result["output_text"],
            }
            if not result["transcript"]:
                raise AssertionError(f"{label} speech produced no transcript")
        out["quiet_peak"] = round(float(np.max(np.abs(quiet))), 4)
        out["loud_peak"] = round(float(np.max(np.abs(audio))), 4)
        return out

    def short_replies(self) -> dict:
        out = {}
        for text in ("Yes.", "Okay.", "I understand."):
            audio, sr = _tts(text, self.cfg)
            result = self._run(f"short-{text.strip('.').lower()}", audio, sr)
            out[text] = {
                "transcript": result["transcript"],
                "output_text": result["output_text"],
                "output_bytes": result["output_bytes"],
            }
            if not result["transcript"]:
                raise AssertionError(f"the short reply {text!r} was not transcribed")
        out["speech_source"] = "Piper TTS (synthetic voice, not a person)"
        return out

    def long_sentence(self) -> dict:
        text = (
            "Please ask the team in Lahore to send the revised schedule before "
            "Thursday, and confirm whether the shipment leaves on Friday morning."
        )
        audio, sr = _tts(text, self.cfg)
        result = self._run("long", audio, sr)
        if not result["output_text"]:
            raise AssertionError("the long sentence produced no reply")
        words = len(result["output_text"].split())
        if words < 5:
            raise AssertionError(f"the long reply was cut to {words} words")
        result["speech_source"] = "Piper TTS (synthetic voice, not a person)"
        result["reply_words"] = words
        return result

    def names_prices_dates(self) -> dict:
        audio, sr = _tts(NAMES, self.cfg)
        result = self._run("names", audio, sr)
        corrected = result["corrected"]
        digits = "".join(ch for ch in corrected if ch.isdigit())
        canonical = "KlangPipe" if "klangpipe" in corrected.lower() else ""
        price = "4500" if "4500" in corrected.replace(",", "") else ""
        if not digits:
            raise AssertionError(f"the digits vanished: {corrected!r}")
        if not canonical:
            raise AssertionError(f"the glossary term was not repaired: {corrected!r}")
        if not price:
            raise AssertionError(f"the price was not kept: {corrected!r}")
        if not result["output_text"]:
            raise AssertionError("the protected sentence produced no reply text")
        result["digits"] = digits
        result["canonical"] = canonical
        result["price"] = price
        result["speech_source"] = "Piper TTS (synthetic voice, not a person)"
        return result

    def grammar_rewriting(self) -> dict:
        text = "I has went to the market and buy three apple."
        audio, sr = _tts(text, self.cfg)
        result = self._run("grammar", audio, sr)
        if not result["output_text"]:
            raise AssertionError("the ungrammatical sentence produced no reply")
        result["action_reason"] = f"{result['action']}:{result.get('reason')}"
        result["speech_source"] = "Piper TTS (synthetic voice, not a person)"
        return result

    def english_to_spanish(self) -> dict:
        text = "The price is 4500 rupees and delivery is tomorrow."
        audio, sr = _tts(text, self.cfg)
        original_mode = self.cfg.runtime.mode
        original_target = self.cfg.llm.target_language
        # The prompt's default target is English, so English->English would be
        # the identity: the target language has to be selected explicitly.
        self.cfg.runtime.mode = "translate"
        self.cfg.llm.target_language = "Spanish"
        try:
            result = self._run("translate", audio, sr)
        finally:
            self.cfg.runtime.mode = original_mode
            self.cfg.llm.target_language = original_target
        spanish = [
            w
            for w in ("precio", "entrega", "mañana", "manana", "rupias", "entrega")
            if w in result["output_text"].lower()
        ]
        if not result["output_text"]:
            raise AssertionError("translation produced no output text")
        if result["output_text"] == result["transcript"]:
            raise AssertionError(
                f"translation mode returned the English sentence unchanged: {result['output_text']!r}"
            )
        result["spanish_markers"] = sorted(set(spanish))
        result["speech_source"] = "Piper TTS (synthetic voice, not a person)"
        return result

    def urdu_and_mixed(self) -> dict:
        urdu, sr, urdu_ref = _load_corpus_audio(URDU_CORPUS)
        mixed, msr, mixed_ref = _load_corpus_audio(MIXED_CORPUS)
        original_model = self.cfg.stt.model
        self.cfg.stt.model = "models/faster-whisper-small"
        if not self.cfg.resolve(self.cfg.stt.model).exists():
            raise Skip("the multilingual small model is not downloaded")
        try:
            self.pipeline.transcriber.cfg.model = self.cfg.stt.model
            self.pipeline.transcriber.close()
            from aivoice.audio.wer_corpus import corpus_wer, edit_ops

            urdu_result = self._run("ur", urdu, sr, lang="ur")
            mixed_result = self._run("mixed", mixed, msr, lang=None)
            # The VAD splits a code-switched clip into pieces; decoding the
            # whole clip with Urdu forced is the other side of that trade-off.
            whole = self.pipeline.transcriber.transcribe(mixed, msr, language="ur")
        finally:
            self.pipeline.transcriber.cfg.model = original_model
            self.pipeline.transcriber.close()
        if not urdu_result["transcript"] or not mixed_result["transcript"]:
            raise AssertionError("Urdu or mixed audio produced no transcript")
        return {
            "urdu": {
                "reference": urdu_ref,
                "transcript": urdu_result["transcript"],
                "wer": corpus_wer([edit_ops(urdu_ref, urdu_result["transcript"])]),
                "output_text": urdu_result["output_text"],
            },
            "mixed": {
                "reference": mixed_ref,
                "transcript": mixed_result["transcript"],
                "wer": corpus_wer([edit_ops(mixed_ref, mixed_result["transcript"])]),
                "output_text": mixed_result["output_text"],
            },
            "mixed_whole_clip_urdu": {
                "transcript": whole.text,
                "wer": corpus_wer([edit_ops(mixed_ref, whole.text)]),
                "note": "whole clip, no VAD, language pinned to ur",
            },
        }

    def empty_and_unintelligible(self) -> dict:
        cases = {
            "silence": np.zeros(16_000 * 2, dtype=np.float32),
            "noise": (_noise(16_000 * 2) * 0.3).astype(np.float32),
        }
        out = {}
        for label, audio in cases.items():
            result = self._run(f"empty-{label}", audio, 16_000)
            out[label] = {
                "transcript": result["transcript"],
                "output_text": result["output_text"],
                "output_bytes": result["output_bytes"],
                "segments": result["segments"],
            }
        if out["silence"]["transcript"]:
            raise AssertionError(f"silence transcribed as {out['silence']['transcript']!r}")
        return out

    def llm_unavailable(self) -> dict:
        from aivoice.errors import ModelMissingError

        # Ungrammatical speech forces a rewrite, so the failure is exercised
        # (a grammatical sentence is fast-skipped and never reaches the LLM).
        audio, sr = _tts("I has went to the market and buy three apple.", self.cfg)
        rewriter = self.pipeline.rewriter

        def fail(*a: Any, **k: Any) -> str:
            raise ModelMissingError("LLM model is missing", hint="run `aivoice download`")

        original = rewriter.rewrite
        rewriter.rewrite = fail  # type: ignore[method-assign]
        try:
            result = self._run("llm-missing", audio, sr)
        finally:
            rewriter.rewrite = original  # type: ignore[method-assign]
        if result["action"] != "rewrite":
            raise AssertionError(f"the failure was never exercised (action {result['action']!r})")
        if not result["output_text"]:
            raise AssertionError("a failed rewrite produced no output text")
        result["fallback"] = "the transcript text when the rewrite raised"
        return result

    def tts_failure(self) -> dict:
        from aivoice.errors import StageError

        audio, sr, _ = _load_corpus_audio(CORPUS, index=4)
        synth = self.pipeline.synthesizer
        original = synth.synthesize

        def fail(*a: Any, **k: Any):
            raise StageError("piper-tts is not installed", hint="install the piper extra")

        synth.synthesize = fail  # type: ignore[method-assign]
        raised = None
        try:
            self._run("tts-fail", audio, sr)
        except StageError as exc:
            raised = str(exc)
        finally:
            synth.synthesize = original  # type: ignore[method-assign]
        if raised is None:
            raise AssertionError("a TTS failure was swallowed without an error")
        return {"raised": raised, "expected": "a clear StageError, not a crash or silence"}

    def stt_rescue(self) -> dict:
        audio, sr, _ = _load_corpus_audio(CORPUS, index=5)
        noisy = (audio + _noise(audio.size, seed=9)).astype(np.float32)
        original = self.cfg.stt.rescue_model
        if not original:
            raise Skip("stt.rescue_model is not configured")
        result = self._run("rescue", noisy, sr)
        result["reference"] = "rescue measured on real weights; see bench_wer_corpus"
        if not result["transcript"]:
            raise AssertionError("noise plus speech produced no transcript at all")
        if self.pipeline.transcriber._rescue_tr is None:
            raise AssertionError(
                "the rescue model never loaded: low confidence did not trigger a second pass"
            )
        result["rescue_model_loaded"] = True
        return result

    def repeated_calls(self) -> dict:
        audio, sr, _ = _load_corpus_audio(CORPUS, index=6)
        first = self._run("repeat-1", audio, sr)
        second = self._run("repeat-2", audio, sr)
        if not first["output_text"] or not second["output_text"]:
            raise AssertionError("one of two consecutive calls produced no reply")
        if second["output_text"].strip() == "":
            raise AssertionError("the second call was empty after the first")
        return {
            "first": {"transcript": first["transcript"], "ms": first["ms"]},
            "second": {"transcript": second["transcript"], "ms": second["ms"]},
        }


SCENARIOS: list[tuple[str, str, Callable[[Checks], dict]]] = [
    ("english_conversation", "1. English speech, ordinary conversation", Checks.english_conversation),
    ("english_noise", "2. English with background noise", Checks.english_noise),
    ("quiet_and_loud", "3. Quiet and loud speech", Checks.quiet_and_loud),
    ("short_replies", "4. Short replies: yes, okay, I understand", Checks.short_replies),
    ("long_sentence", "5. Long sentence, multiple clauses", Checks.long_sentence),
    ("names_prices_dates", "6. Names, prices, dates, numbers", Checks.names_prices_dates),
    ("grammar_rewriting", "7. Grammar rewriting", Checks.grammar_rewriting),
    ("english_to_spanish", "8. English to Spanish translation", Checks.english_to_spanish),
    ("urdu_and_mixed", "9. Urdu and mixed Urdu-English", Checks.urdu_and_mixed),
    ("empty_and_unintelligible", "10. Empty audio, silence, unintelligible", Checks.empty_and_unintelligible),
    ("llm_unavailable", "11. LLM unavailable or timing out", Checks.llm_unavailable),
    ("tts_failure", "12. TTS failure or missing model", Checks.tts_failure),
    ("stt_rescue", "13. STT low-confidence rescue", Checks.stt_rescue),
    ("repeated_calls", "14. Repeated calls without restarting", Checks.repeated_calls),
]


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", action="append", default=None,
                        help="run only these scenario ids (repeatable)")
    parser.add_argument("--json", default=None)
    args = parser.parse_args()

    selected = [s for s in SCENARIOS if not args.only or s[0] in args.only]
    checks = Checks()
    _require_models(checks.cfg)
    report: dict[str, Any] = {"scenarios": {}, "measured_at": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                                         time.gmtime())}
    failures = 0
    for sid, title, fn in selected:
        started = time.perf_counter()
        try:
            data = fn(checks)
            status = "PASS"
        except Skip as exc:
            data, status = {"reason": str(exc)}, "SKIP"
        except AssertionError as exc:
            data, status = {"error": str(exc)}, "FAIL"
            failures += 1
        except Exception as exc:  # noqa: BLE001
            data, status = {"error": f"{type(exc).__name__}: {exc}"}, "FAIL"
            failures += 1
        entry = {
            "title": title,
            "status": status,
            "seconds": round(time.perf_counter() - started, 1),
            "data": data,
        }
        report["scenarios"][sid] = entry
        print(f"[{status}] {title} ({entry['seconds']} s)")
        if status != "PASS":
            print(f"        {data}")
        if status == "PASS" and isinstance(data, dict):
            for key in ("transcript", "output_text"):
                if data.get(key):
                    print(f"        {key}: {data[key]!r}")

    report["memory_mb"] = {
        "start": round(checks.rss_at_start, 1),
        "end": round(current_rss_mb(), 1),
        "peak": round(peak_rss_mb(), 1),
    }
    report["failures"] = failures
    print(
        f"\n{len(selected) - failures - sum(1 for e in report['scenarios'].values() if e['status'] == 'SKIP')}"
        f"/{len(selected)} passed, {sum(1 for e in report['scenarios'].values() if e['status'] == 'SKIP')} skipped,"
        f" {failures} failed; peak RSS {report['memory_mb']['peak']} MB"
    )
    if args.json:
        path = Path(args.json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"report -> {path}")
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
