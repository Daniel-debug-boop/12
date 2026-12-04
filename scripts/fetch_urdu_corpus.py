#!/usr/bin/env python3
"""Fetch real Urdu and Urdu-English benchmark recordings (UrduSpeech, CC BY 4.0).

A WER for Urdu is only meaningful against what was actually said, so this
script downloads the manually validated benchmark split of
`ASLP-lab/UrduSpeech <https://huggingface.co/datasets/ASLP-lab/UrduSpeech>`_:
real recordings with transcriptions corrected by native Urdu annotators.

Two sets are written, each with its own ``manifest.json``:

* ``--dest-urdu``: standard Pakistani Urdu (US-benchmark-Std), decoded as Urdu;
* ``--dest-mixed``: Urdu-English code-switched speech (US-benchmark-CS), where
  sentences switch language mid-way, decoded without a pinned language.

Every utterance spans the benchmark categories (comedy, drama, film, interviews,
...), so several speakers are represented. Nothing is redistributed with the
project: the audio lands in a git-ignored directory whose manifest records the
source, licence and citation.

Run:
    python scripts/fetch_urdu_corpus.py
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import time
import urllib.parse
import urllib.request
from pathlib import Path

URDU_URL = "https://huggingface.co/datasets/ASLP-lab/UrduSpeech"
URDU_LICENCE = "CC BY 4.0"
URDU_CITATION = (
    "UrduSpeech: a 156-hour Urdu speech corpus with 12-dimension paralinguistic "
    "annotations (arXiv 2605.17846), benchmark split corrected by native annotators"
)
SAMPLE_RATE = 16_000
SUBSETS = {
    "std": "US-benchmark-Std",
    "cs": "US-benchmark-CS",
}

log = logging.getLogger("fetch_urdu_corpus")


def _get(url: str, *, timeout: float = 120.0) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "aivoice-urdu-corpus/1"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def _tree(path: str) -> list[dict]:
    url = f"https://huggingface.co/api/datasets/ASLP-lab/UrduSpeech/tree/main/{path}?recursive=true"
    return json.loads(_get(url))


def _resolve(path: str) -> str:
    quoted = urllib.parse.quote(path)
    return f"{URDU_URL}/resolve/main/{quoted}"


def fetch_subset(
    dest: Path,
    *,
    subset: str,
    per_category: int,
    language: str | None,
    max_seconds: float = 20.0,
    timeout: float = 120.0,
) -> dict:
    """Write ``per_category`` recordings per category and return the manifest."""
    import soundfile as sf

    from aivoice.audio.resample import resample

    folder = SUBSETS[subset]
    dest.mkdir(parents=True, exist_ok=True)
    categories = sorted(
        entry["path"].rsplit("/", 1)[-1]
        for entry in _tree(f"benchmark/{folder}/long")
        if entry["type"] == "directory"
    )
    if not categories:
        raise SystemExit(f"no categories under {folder}")

    written: list[dict[str, object]] = []
    started = time.time()
    for category in categories:
        meta_path = f"benchmark/{folder}/long/{category}/clean_transcription.jsonl"
        try:
            payload = _get(_resolve(meta_path), timeout=timeout)
        except urllib.error.HTTPError as exc:
            # Not every category in the tree ships a transcription file.
            log.warning("skipping %s: %s", category, exc)
            continue
        rows = [
            json.loads(line)
            for line in payload.decode("utf-8").splitlines()
            if line.strip()
        ]
        names = {
            entry["path"].rsplit("/", 1)[-1].lower(): entry["path"]
            for entry in _tree(f"benchmark/{folder}/long/{category}/audio")
            if entry["type"] == "file"
        }
        kept = 0
        for row in rows:
            if kept >= per_category:
                break
            clip = str(row.get("Audio_Clip") or "").lower()
            reference = str(row.get("ground_truth") or row.get("Transcription") or "").strip()
            path = names.get(clip)
            if not path or not reference:
                continue
            audio, sr = sf.read(io.BytesIO(_get(_resolve(path), timeout=timeout)),
                                dtype="float32", always_2d=True)
            mono = audio.mean(axis=1)
            if sr != SAMPLE_RATE:
                mono = resample(mono, sr, SAMPLE_RATE)
            if len(mono) / SAMPLE_RATE > max_seconds:
                continue
            wav = f"{Path(clip).stem}.wav"
            sf.write(dest / wav, mono, SAMPLE_RATE, subtype="PCM_16")
            written.append(
                {
                    "id": Path(clip).stem,
                    "wav": wav,
                    "reference": reference,
                    "speaker": str(row.get("Speaker_id") or ""),
                    "category": category,
                    "language": language,
                    "seconds": round(len(mono) / SAMPLE_RATE, 3),
                }
            )
            kept += 1
            log.info("kept %s/%s (%s, %.2f s)", category, wav, row.get("Speaker_id"),
                     len(mono) / SAMPLE_RATE)

    if not written:
        raise SystemExit(f"no {subset} utterances could be read from {URDU_URL}")
    manifest = {
        "source": f"{URDU_URL} (benchmark/{folder})",
        "licence": URDU_LICENCE,
        "citation": URDU_CITATION,
        "language": language or "mixed",
        "subset": subset,
        "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "download_seconds": round(time.time() - started, 1),
        "utterances": written,
    }
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest-urdu", default="content/wer_corpus_urdu")
    parser.add_argument("--dest-mixed", default="content/wer_corpus_mixed")
    parser.add_argument("--per-category", type=int, default=2,
                        help="utterances kept per category and subset")
    parser.add_argument("--only", choices=["std", "cs"], default=None,
                        help="fetch only one subset")
    parser.add_argument("--max-seconds", type=float, default=20.0,
                        help="skip recordings longer than this (decode time)")
    args = parser.parse_args()

    targets = []
    if args.only in (None, "std"):
        targets.append((Path(args.dest_urdu), "std", "ur"))
    if args.only in (None, "cs"):
        targets.append((Path(args.dest_mixed), "cs", None))
    for dest, subset, language in targets:
        manifest = fetch_subset(
            dest,
            subset=subset,
            per_category=args.per_category,
            language=language,
            max_seconds=args.max_seconds,
        )
        total_s = sum(float(u["seconds"]) for u in manifest["utterances"])
        print(
            f"{subset} -> {dest}: {len(manifest['utterances'])} utterances, "
            f"{total_s:.1f} s of speech, {manifest['licence']}"
        )


if __name__ == "__main__":
    main()
