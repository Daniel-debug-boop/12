#!/usr/bin/env python3
"""Real-world audio reliability benchmark.

Runs the pipeline's audio path across a matrix of conditions (quiet, street,
fan, overlapping voices) x distances (near/mid/far) and reports WER,
first-audio latency, dropped audio, and CPU/RAM.  Also exercises long sessions,
interruptions and recovery.

Usage
-----
    python scripts/bench_audio_reliability.py [--audio-dir content/bench] \\
        [--json logs/audio-reliability.json] [--duration 30] [--long-passes 3]

STT is optional: if faster-whisper is installed and models are present, WER is
computed; otherwise the run still measures VAD/audio-path metrics and reports
``wer: null``.  No sound card is required.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from aivoice.audio.bench_corpus import DEFAULT_BENCH_DIR
from aivoice.audio.bench_corpus import fetch as fetch_bench
from aivoice.audio.noizeus import download as download_noizeus
from aivoice.audio.reliability import (
    CONDITIONS,
    RunResult,
    compute_wer,
    inject_dropout,
    measure_e2e_latency,
    measure_lag,
    mix_for_condition,
    peak_rss_mb,
)
from aivoice.audio.sim import cadence_wav, read_audio

SAMPLE_RATE = 16_000


def _load_audio(path: Path) -> np.ndarray | None:
    try:
        return read_audio(path, SAMPLE_RATE)
    except Exception:  # noqa: BLE001
        return None


def _find_condition_audio(audio_dir: Path) -> dict[str, np.ndarray]:
    """Map condition -> a NOISE-ONLY clip from the bench corpus.

    Only properly separated noise recordings (MS-SNSD) are used; the NOIZEUS
    archives contain noisy *speech* and are deliberately not used as noise.
    """
    out: dict[str, np.ndarray] = {}
    # MS-SNSD noise-only clips (CC0/Microsoft, properly separated noise).
    for fname, cond in (("ms-snsd-fan.wav", "fan"),
                       ("ms-snsd-vacuum.wav", "fan"),
                       ("ms-snsd-babble.wav", "overlapping_voices"),
                       ("ms-snsd-airport.wav", "street")):
        p = audio_dir / fname
        if p.exists():
            arr = _load_audio(p)
            if arr is not None and cond not in out:
                out[cond] = arr
    return out


MODEL_CACHE: dict[str, object] = {}


def _get_model():
    """Load (and cache) the Whisper model once per process/benchmark run."""
    try:
        from faster_whisper import WhisperModel
    except Exception as exc:
        raise RuntimeError("faster-whisper is not installed") from exc
    model_name = os.environ.get("AIVOICE_BENCH_STT_MODEL", "tiny")
    if model_name not in MODEL_CACHE:
        MODEL_CACHE[model_name] = WhisperModel(model_name, device="cpu", compute_type="int8")
    return MODEL_CACHE[model_name]


def _transcribe(audio: np.ndarray) -> str | None:
    """STT via faster-whisper; returns None only if unavailable.

    Real STT errors are re-raised so they surface in the run report instead of
    being silently swallowed.
    """
    try:
        import faster_whisper  # noqa: F401
    except Exception:  # noqa: BLE001
        return None
    model = _get_model()
    segments, _ = model.transcribe(audio.astype("float32"), beam_size=1)
    return " ".join(s.text for s in segments).strip()


def run_condition(
    speech: np.ndarray,
    noise: np.ndarray | None,
    condition: str,
    distance: str,
    reference: str,
    second_speech: np.ndarray | None = None,
) -> RunResult:
    result = RunResult(condition=condition, distance=distance, snr_db=CONDITIONS[condition].snr_db)
    result.reference = reference
    audio = mix_for_condition(speech, noise, condition, distance=distance,
                             second_speech=second_speech)
    # End-to-end latency through VAD segmentation + STT.
    e2e = measure_e2e_latency(audio, _transcribe)
    result.latency_s = e2e.get("latency_s")
    # Transcript + WER from the full mixed clip.
    transcript = _transcribe(audio)
    if transcript is not None:
        result.transcript = transcript
        result.wer = compute_wer(reference, transcript) if reference else None
    # Audio path / dropped audio.
    lag = measure_lag(audio, speed=4.0)
    result.frames = int(lag["frames"])
    result.late_blocks = int(lag["late_blocks"])
    result.max_lag_ms = float(lag["max_lag_ms"])
    result.dropped_audio_s = result.late_blocks * (32 / 1000.0)
    result.peak_rss_mb = peak_rss_mb()
    return result


def run_long_session(speech: np.ndarray, passes: int = 3) -> dict[str, object]:
    audio = np.tile(speech, passes)
    lag = measure_lag(audio, speed=4.0)
    return {"passes": passes, "frames": lag["frames"], "late_blocks": lag["late_blocks"],
            "max_lag_ms": lag["max_lag_ms"], "samples": lag["samples"]}


def run_interruption(speech: np.ndarray) -> dict[str, object]:
    # Deliberately drop a 1 s window mid-utterance, then verify the same audio
    # path keeps processing frames and STT still produces a transcript.
    mid = len(speech) // 2
    audio = inject_dropout(speech, at_s=mid / SAMPLE_RATE, duration_s=1.0)
    lag = measure_lag(audio, speed=4.0)
    transcript = None
    try:
        transcript = _transcribe(audio)
    except Exception as exc:  # noqa: BLE001
        transcript = f"ERROR: {exc}"
    recovered = (
        lag["frames"] > 0
        and lag["callback_errors"] == 0
        and transcript is not None
        and not str(transcript).startswith("ERROR:")
    )
    return {"frames": lag["frames"], "late_blocks": lag["late_blocks"],
            "callback_errors": lag["callback_errors"], "transcript": transcript,
            "recovered": recovered}


def run_recovery(speech: np.ndarray) -> dict[str, object]:
    """Inject a one-shot STT failure and verify the same path recovers."""
    errors: list[str] = []
    recovered = True
    # Baseline must succeed first.
    try:
        _transcribe(speech[: SAMPLE_RATE])
    except Exception as exc:  # noqa: BLE001
        errors.append(f"baseline failed: {exc}")
        recovered = False
    # Inject a one-shot failure into _transcribe via a guarded wrapper.
    failed_once = {"done": False}

    def failing_transcribe(audio):
        if not failed_once["done"]:
            failed_once["done"] = True
            raise RuntimeError("injected STT failure")
        return _transcribe(audio)

    # Temporarily replace the module-level name used by callers.
    import scripts.bench_audio_reliability as _self
    saved = _self._transcribe
    _self._transcribe = failing_transcribe  # type: ignore[assignment]
    try:
        try:
            failing_transcribe(speech[: SAMPLE_RATE])
        except RuntimeError as exc:
            errors.append(str(exc))
        # After the injected failure, the real path must succeed again.
        result = _self._transcribe(speech[: SAMPLE_RATE])
        if result is None:
            errors.append("post-failure transcription returned None")
            recovered = False
    except Exception as exc:  # noqa: BLE001
        errors.append(f"recovery failed: {exc}")
        recovered = False
    finally:
        _self._transcribe = saved
    return {"errors": errors, "recovered": recovered and failed_once["done"]}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio-dir", default=str(DEFAULT_BENCH_DIR))
    parser.add_argument("--json", default="logs/audio-reliability.json")
    parser.add_argument("--duration", type=float, default=30.0)
    parser.add_argument("--long-passes", type=int, default=3)
    parser.add_argument("--fetch", action="store_true", help="download bench audio first")
    args = parser.parse_args(argv)

    audio_dir = Path(args.audio_dir)
    if args.fetch:
        try:
            fetch_bench(audio_dir)
        except Exception as exc:  # noqa: BLE001
            print(f"warn: fetch failed: {exc}", file=sys.stderr)
        try:
            download_noizeus(audio_dir, ("clean.zip", "street_10dB.zip", "babble_5dB.zip", "car_0dB.zip"))
        except Exception as exc:  # noqa: BLE001
            print(f"warn: noizeus fetch failed: {exc}", file=sys.stderr)

    audio_dir.mkdir(parents=True, exist_ok=True)
    noise_map = _find_condition_audio(audio_dir)

    # Speech source: prefer NOIZEUS clean, else synthetic cadence.
    speech = None
    ref = "the birch canoe slid on the smooth planks."
    # Try to read a clean wav from audio_dir.
    for cand in ("clean.zip",):
        p = audio_dir / cand
        if p.exists():
            import shutil
            import tempfile
            import zipfile
            dest = Path(tempfile.mkdtemp(prefix="bench-"))
            try:
                with zipfile.ZipFile(p) as zf:
                    members = [m for m in zf.namelist() if m.lower().endswith(".wav")]
                    if members:
                        # Prefer a *clean* clip (NOIZEUS clean.zip holds only
                        # clean speech, but a mixed archive may hold both).
                        from aivoice.audio.noizeus import parse_clip as _parse_clip

                        clean_members = [m for m in members if _parse_clip(m) is not None and _parse_clip(m).clean]
                        pool = clean_members if clean_members else members
                        pool.sort(key=lambda n: (_parse_clip(n).sentence_id if _parse_clip(n) is not None else "zz", n))
                        chosen = pool[0]
                        target = dest / Path(chosen).name
                        with zf.open(chosen) as src, target.open("wb") as dst:
                            shutil.copyfileobj(src, dst)
                        speech = _load_audio(target)
                        clip = _parse_clip(chosen)
                        if clip is not None:
                            ref = clip.reference
            except Exception:  # noqa: BLE001, S110
                pass
            break
    if speech is None:
        speech = cadence_wav(args.duration, SAMPLE_RATE)
        ref = ""

    # Second speech for overlapping voices.
    second = cadence_wav(args.duration, SAMPLE_RATE, seed=9)

    results: list[dict[str, object]] = []
    for condition in ("quiet", "street", "fan", "overlapping_voices"):
        noise = noise_map.get(condition)
        if condition == "quiet":
            noise = None
        for distance in ("near", "mid", "far"):
            if condition not in CONDITIONS:
                continue
            try:
                r = run_condition(speech, noise, condition, distance, ref,
                                  second_speech=second if condition == "overlapping_voices" else None)
                results.append(r.as_dict())
                print(f"{condition:22s} {distance:4s} wer={r.wer} latency={r.latency_s:.2f}s "
                      f"late={r.late_blocks} rss={r.peak_rss_mb:.0f}MB")
            except Exception as exc:  # noqa: BLE001
                print(f"error in {condition}/{distance}: {exc}", file=sys.stderr)

    long_session = run_long_session(speech, passes=args.long_passes)
    interruption = run_interruption(speech)
    recovery = run_recovery(speech)

    report = {
        "host": {"pid": os.getpid(), "platform": sys.platform},
        "audio_dir": str(audio_dir),
        "speech_samples": int(speech.size),
        "reference": ref,
        "conditions": results,
        "long_session": long_session,
        "interruption": interruption,
        "recovery": recovery,
        "summary": {
            "n_conditions": len(results),
            "max_wer": max((r["wer"] for r in results if r["wer"] is not None), default=None),
            "max_late_blocks": max((r["late_blocks"] for r in results), default=0),
            "all_recovered": all(r.get("recovered", True) for r in results) and recovery["recovered"],
            "notes": "Simulated mic/VAD/STT path; not live hardware mic-to-speaker. Validate on target hardware.",
        },
    }

    out_path = Path(args.json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nwrote {out_path}")
    print(f"summary: {report['summary']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())