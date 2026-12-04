#!/usr/bin/env python3
"""Measure raw-versus-denoised WER on real speech with a real Whisper model.

This is the *measured* denoising benchmark. It refuses to run without:

* a real corpus of recordings with published transcripts
  (``scripts/fetch_wer_corpus.py``), and
* real faster-whisper weights (``aivoice download --only stt``).

There is deliberately no fallback: the previous script scored a synthetic tone
pattern against a fixed sentence and substituted the reference text whenever the
model was unavailable, which produced a "WER" that measured nothing. Here an
unavailable model or transcript is an error, not a number.

SNR is swept over -10, -5, 0, 5, 10, 15 and 20 dB, plus the clean recording.
Each cell reports raw and denoised WER (micro-averaged over the corpus), the
denoiser and STT latency, STT real-time factor and process RSS.

Run:
    python scripts/fetch_wer_corpus.py --dest content/wer_corpus
    python -m aivoice download --only stt
    python scripts/bench_wer_corpus.py --corpus content/wer_corpus
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import platform
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from aivoice.audio.reliability import current_rss_mb, mix_snr, peak_rss_mb
from aivoice.audio.wer_corpus import (
    NOISE_KINDS,
    SAMPLE_RATE,
    SNR_LEVELS,
    corpus_wer,
    deterministic_noise,
    edit_ops,
    load_corpus,
    measure_snr_db,
    read_utterance,
)
from aivoice.config import PROJECT_ROOT, DenoiseConfig, SttConfig
from aivoice.stages.denoise import Denoiser

log = logging.getLogger("bench_wer_corpus")


@dataclass
class UtteranceScore:
    id: str
    reference: str
    raw: str
    denoised: str
    raw_ops: dict[str, int]
    denoised_ops: dict[str, int]


@dataclass
class SnrRow:
    label: str
    snr_db: float | None
    actual_snr_db: float | None
    utterances: int
    reference_words: int
    raw_wer: float
    denoised_wer: float
    raw_errors: int
    denoised_errors: int
    denoise_ms: float
    processed_utterances: int
    mean_gate_snr_db: float | None
    stt_raw_ms: float
    stt_denoised_ms: float
    audio_s: float
    rtf_raw: float
    rtf_denoised: float
    scores: list[UtteranceScore] = field(default_factory=list)

    def as_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["scores"] = [asdict(s) for s in self.scores]
        return data


def _resolve_model(model: str | None) -> str:
    """Return a local model path, or fail: there is no synthetic stand-in."""
    from aivoice.download import ARTIFACTS

    candidate = model
    if candidate is None:
        candidate = SttConfig().model
    path = Path(candidate)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if path.is_dir() and (path / "model.bin").exists():
        return str(path)
    shipped = sorted(
        a.dest for a in ARTIFACTS if a.group == "stt" and a.tiers is None
    )
    raise SystemExit(
        f"no real Whisper weights at {path}: this benchmark never substitutes a "
        f"fake transcript.\n  fetch them with `python -m aivoice download --only stt`"
        f"\n  (or point --model at one of: {', '.join(shipped)})"
    )


def _load_transcriber(model: str, language: str | None = "en"):
    from aivoice.stages.stt import Transcriber

    # Pin the language: with ``auto`` the transcriber upgrades base.en to the
    # multilingual small model when that is installed, so the report would name
    # a model that did not decode the audio.
    cfg = SttConfig(
        model=model, language=language, rescue_model=None, normalize_audio=True
    )
    tr = Transcriber(cfg)
    tr.load()
    if tr._model is None:  # defensive: load() must not return silently
        raise SystemExit(f"faster-whisper did not load {model}")
    return tr


def _transcribe(tr, audio: np.ndarray) -> str:
    """One real decode. A failure is an error: no last-resort hypothesis."""
    result = tr.transcribe(audio, SAMPLE_RATE)
    return result.text


def run(
    *,
    corpus_dir: Path,
    model: str | None = None,
    language: str | None = "en",
    snr_levels: tuple[float, ...] = SNR_LEVELS,
    limit: int | None = None,
    max_per_speaker: int | None = None,
    denoise_backend: str = "spectral",
    denoise_strength: float = 0.8,
    bypass_snr_db: float | None = None,
    noise_kind: str = "pink",
    agc: bool | None = None,
    seed: int = 20251203,
) -> dict:
    manifest = load_corpus(corpus_dir)
    utterances = list(manifest.utterances)
    if max_per_speaker is not None:
        # A short sweep must still span speakers, not repeat one of them.
        kept: list = []
        seen: dict[str, int] = {}
        for utt in utterances:
            count = seen.get(utt.speaker, 0)
            if count < max_per_speaker:
                kept.append(utt)
                seen[utt.speaker] = count + 1
        utterances = kept
    if limit is not None:
        utterances = utterances[:limit]

    rss_before = current_rss_mb()
    model_path = _resolve_model(model)
    tr = _load_transcriber(model_path, language)
    resolved = tr._resolve_model()
    rss_loaded = current_rss_mb()
    log.info("model %s loaded (RSS %.0f -> %.0f MB)", model_path, rss_before, rss_loaded)

    denoise_cfg = DenoiseConfig(backend=denoise_backend, strength=denoise_strength)
    if bypass_snr_db is not None:
        denoise_cfg.bypass_snr_db = float(bypass_snr_db)
    if agc is not None:
        denoise_cfg.agc = bool(agc)
    denoiser = Denoiser(denoise_cfg)
    denoiser.warmup()
    effective_backend = denoiser.backend

    loaded = []
    for index, utt in enumerate(utterances):
        audio, sr = read_utterance(corpus_dir, utt)
        if sr != SAMPLE_RATE:
            raise SystemExit(f"{utt.id}: {sr} Hz corpus audio, expected {SAMPLE_RATE}")
        loaded.append(
            (
                utt,
                audio,
                deterministic_noise(audio.size, seed=seed + index, kind=noise_kind),
            )
        )
    audio_s = sum(a.size for _u, a, _n in loaded) / SAMPLE_RATE

    rows: list[SnrRow] = []
    cells = [("clean", None)] + [(f"snr{int(snr):+d}", snr) for snr in snr_levels]
    for label, snr in cells:
        raw_scores: list[dict[str, int]] = []
        den_scores: list[dict[str, int]] = []
        scores: list[UtteranceScore] = []
        denoise_ms = stt_raw_ms = stt_den_ms = 0.0
        actual_snrs: list[float] = []
        gated = 0
        gate_snrs: list[float] = []
        for utt, clean, noise in loaded:
            mixed = clean if snr is None else mix_snr(clean, noise, snr)
            if snr is not None:
                actual_snrs.append(measure_snr_db(clean[: mixed.size], mixed - clean[: mixed.size]))
            t0 = time.perf_counter()
            denoised = denoiser.process(mixed, SAMPLE_RATE)
            denoise_ms += (time.perf_counter() - t0) * 1000.0
            # For the spectral gate `last_gated` says whether the gate ran;
            # RNNoise and DeepFilterNet always process, so they count too.
            if denoiser.last_gated or denoise_backend != "spectral":
                gated += 1
                gate_snrs.append(float(denoiser.last_snr_db))

            t0 = time.perf_counter()
            raw_text = _transcribe(tr, mixed)
            stt_raw_ms += (time.perf_counter() - t0) * 1000.0

            t0 = time.perf_counter()
            den_text = _transcribe(tr, denoised)
            stt_den_ms += (time.perf_counter() - t0) * 1000.0

            raw_ops = edit_ops(utt.reference, raw_text)
            den_ops = edit_ops(utt.reference, den_text)
            raw_scores.append(raw_ops)
            den_scores.append(den_ops)
            scores.append(
                UtteranceScore(
                    id=utt.id,
                    reference=utt.reference,
                    raw=raw_text,
                    denoised=den_text,
                    raw_ops=raw_ops,
                    denoised_ops=den_ops,
                )
            )

        n = max(1, len(loaded))
        row = SnrRow(
            label=label,
            snr_db=snr,
            actual_snr_db=(
                round(float(np.mean(actual_snrs)), 2) if actual_snrs else None
            ),
            utterances=len(loaded),
            reference_words=sum(s["reference_words"] for s in raw_scores),
            raw_wer=corpus_wer(raw_scores),
            denoised_wer=corpus_wer(den_scores),
            raw_errors=sum(s["errors"] for s in raw_scores),
            denoised_errors=sum(s["errors"] for s in den_scores),
            denoise_ms=round(denoise_ms / n, 1),
            processed_utterances=gated,
            mean_gate_snr_db=(
                round(float(np.mean(gate_snrs)), 1) if gate_snrs else None
            ),
            stt_raw_ms=round(stt_raw_ms / n, 1),
            stt_denoised_ms=round(stt_den_ms / n, 1),
            audio_s=round(sum(a.size for _u, a, _n in loaded) / SAMPLE_RATE, 2),
            rtf_raw=round((stt_raw_ms / 1000.0) / max(1e-6, audio_s), 3),
            rtf_denoised=round((stt_den_ms / 1000.0) / max(1e-6, audio_s), 3),
            scores=scores,
        )
        rows.append(row)
        log.info(
            "%s: raw WER %.3f -> denoised %.3f (actual SNR %s dB)",
            label, row.raw_wer, row.denoised_wer, row.actual_snr_db,
        )

    rss_after_run = current_rss_mb()
    rss_peak = peak_rss_mb()
    tr.close()
    rss_after_close = current_rss_mb()
    return {
        "benchmark": "raw-vs-denoised WER on real speech",
        "model": model_path,
        "model_resolved": resolved,
        "language": language,
        "corpus": {
            "path": str(corpus_dir),
            "source": manifest.source,
            "licence": manifest.licence,
            "citation": manifest.citation,
            "utterances": len(loaded),
            "speech_seconds": round(audio_s, 2),
            "noise": f"synthetic seeded {noise_kind} noise (deterministic)",
            "noise_kind": noise_kind,
            "seed": seed,
        },
        "denoiser": {
            "backend": denoise_backend,
            "backend_used": effective_backend,
            "strength": denoise_strength,
            "bypass_snr_db": float(denoise_cfg.bypass_snr_db),
            "agc": bool(denoise_cfg.agc),
        },
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "cpu_count": os.cpu_count(),
        },
        "memory_mb": {
            # `current` can fall after a model is closed; `peak` is the kernel's
            # high-water mark and is the ceiling these numbers should be read as.
            "current_before_model_load": round(rss_before, 1),
            "current_after_model_load": round(rss_loaded, 1),
            "current_after_run": round(rss_after_run, 1),
            "current_after_close": round(rss_after_close, 1),
            "peak": round(rss_peak, 1),
        },
        "rows": [row.as_dict() for row in rows],
        "measured_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def _print_table(result: dict) -> None:
    print(
        "\nSNR      actual  utts  applied  words  raw WER  den WER  gain    "
        "denoise(ms)  stt_raw(ms)  stt_den(ms)  RTF_den  peak RSS(MB)"
    )
    peak = result["memory_mb"]["peak"]
    for row in result["rows"]:
        actual = "-" if row["actual_snr_db"] is None else f"{row['actual_snr_db']:+.1f}"
        print(
            f"{row['label']:<7}  {actual:>6}  {row['utterances']:4d}  "
            f"{row['processed_utterances']:5d}  {row['reference_words']:5d}  "
            f"{row['raw_wer']:7.3f}  {row['denoised_wer']:7.3f}  "
            f"{row['raw_wer'] - row['denoised_wer']:+6.3f}  "
            f"{row['denoise_ms']:11.1f}  {row['stt_raw_ms']:11.1f}  "
            f"{row['stt_denoised_ms']:10.1f}  {row['rtf_denoised']:7.3f}  {peak:7.1f}"
        )
    print(
        f"\nmodel: {result['model_resolved']} (language {result['language']})"
        f"\ncorpus: {result['corpus']['utterances']} real "
        f"utterances, {result['corpus']['speech_seconds']} s, "
        f"{result['corpus']['licence']} ({result['corpus']['citation']})\n"
        f"WER is micro-averaged over the corpus; noise is synthetic and seeded, "
        f"the speech and transcripts are real."
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default="content/wer_corpus", help="corpus directory")
    parser.add_argument("--model", default=None, help="local faster-whisper model path")
    parser.add_argument("--snr", type=float, nargs="*", default=list(SNR_LEVELS),
                        help="SNR levels in dB (default: -10 -5 0 5 10 15 20)")
    parser.add_argument("--limit", type=int, default=None, help="use only N utterances")
    parser.add_argument(
        "--max-per-speaker",
        type=int,
        default=None,
        help="keep at most N utterances per speaker, so a short sweep spans speakers",
    )
    parser.add_argument(
        "--denoiser",
        choices=["none", "spectral", "rnnoise", "deepfilter"],
        default="spectral",
        help="denoiser under test (none = bypass; default: spectral)",
    )
    parser.add_argument("--strength", type=float, default=0.8, help="gate strength")
    parser.add_argument(
        "--noise",
        choices=list(NOISE_KINDS),
        default="pink",
        help="synthetic noise spectrum mixed into the real speech",
    )
    parser.add_argument(
        "--bypass-above",
        type=float,
        default=None,
        help="skip the gate above this estimated SNR in dB (default: config value 15)",
    )
    parser.add_argument(
        "--agc",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="automatic gain control (default: config value true); --no-agc isolates the gate",
    )
    parser.add_argument("--language", default="en",
                        help="pin the decode language (default: en)")
    parser.add_argument("--json", default=None, help="write the full report here")
    args = parser.parse_args()

    result = run(
        corpus_dir=Path(args.corpus),
        model=args.model,
        language=args.language or None,
        snr_levels=tuple(args.snr),
        limit=args.limit,
        max_per_speaker=args.max_per_speaker,
        denoise_backend=args.denoiser,
        denoise_strength=args.strength,
        bypass_snr_db=args.bypass_above,
        noise_kind=args.noise,
        agc=args.agc,
    )
    _print_table(result)
    if args.json:
        path = Path(args.json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"\nreport -> {path}")


if __name__ == "__main__":
    main()
