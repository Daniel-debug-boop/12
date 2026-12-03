#!/usr/bin/env python3
"""Fetch a small real-speech corpus with published transcripts (LibriSpeech).

Streams the start of ``dev-clean.tar.gz`` (OpenSLR 12, CC BY 4.0) and keeps the
first chapters' utterances as 16 kHz mono WAV plus their official transcripts,
so ``scripts/bench_wer_corpus.py`` can score a real WER. Only the beginning of
the archive is downloaded: the stream is closed once enough utterances are in.

Nothing is redistributed with the project: the audio lands in a git-ignored
directory and ``manifest.json`` records the source, licence and citation.
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import tarfile
import time
import urllib.request
from pathlib import Path

from aivoice.audio.wer_corpus import (
    CORPUS_CITATION,
    CORPUS_LICENCE,
    CORPUS_URL,
)

log = logging.getLogger("fetch_wer_corpus")


def _read_flac(data: bytes):
    import soundfile as sf

    audio, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=False)
    return audio, int(sr)


def fetch_corpus(
    dest: Path,
    *,
    utterances: int = 30,
    url: str = CORPUS_URL,
    max_chapter_files: int = 80,
    timeout: float = 120.0,
) -> dict:
    """Write ``utterances`` WAVs plus ``manifest.json``; return the manifest."""
    import soundfile as sf

    dest.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "aivoice-wer-corpus/1"})
    written: list[dict[str, object]] = []
    transcript: dict[str, str] = {}
    buffered: dict[str, bytes] = {}
    chapter = ""
    started = time.time()

    with (
        urllib.request.urlopen(request, timeout=timeout) as response,
        tarfile.open(fileobj=response, mode="r|gz") as tar,
    ):
            for member in tar:
                name = member.name
                if not member.isfile():
                    continue
                path = Path(name)
                if path.name.endswith(".trans.txt"):
                    chapter = path.parent.name
                    handle = tar.extractfile(member)
                    if handle is None:
                        continue
                    for line in handle.read().decode("utf-8", "replace").splitlines():
                        uid, _, text = line.partition(" ")
                        if uid and text.strip():
                            transcript[uid] = text.strip()
                    for uid, data in list(buffered.items()):
                        text = transcript.get(uid)
                        if not text:
                            continue
                        if len(written) >= utterances:
                            break
                        written.append(_write_utterance(dest, uid, data, text, chapter, sf))
                        buffered.pop(uid, None)
                    transcript.clear()
                    buffered.clear()
                elif path.suffix.lower() in (".flac", ".wav"):
                    if len(buffered) >= max_chapter_files:
                        continue
                    handle = tar.extractfile(member)
                    if handle is not None:
                        buffered[path.stem] = handle.read()
                if len(written) >= utterances:
                    break

    if not written:
        raise SystemExit(f"no utterances could be read from {url}")

    manifest = {
        "source": url,
        "licence": CORPUS_LICENCE,
        "citation": CORPUS_CITATION,
        "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "download_seconds": round(time.time() - started, 1),
        "utterances": written,
    }
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _write_utterance(dest: Path, uid: str, data: bytes, text: str, chapter: str, sf) -> dict:
    audio, sr = _read_flac(data)
    if sr != 16000:
        raise SystemExit(f"{uid}: unexpected sample rate {sr}; LibriSpeech is 16 kHz")
    wav = f"{uid}.wav"
    sf.write(dest / wav, audio, sr, subtype="PCM_16")
    log.info("kept %s (%s, %.2f s)", uid, chapter, len(audio) / sr)
    return {
        "id": uid,
        "wav": wav,
        "reference": text,
        "speaker": uid.split("-")[0],
        "chapter": chapter,
        "seconds": round(len(audio) / sr, 3),
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", default="content/wer_corpus", help="output directory")
    parser.add_argument("--utterances", type=int, default=30, help="utterances to keep")
    parser.add_argument("--url", default=CORPUS_URL, help="corpus archive URL")
    args = parser.parse_args()

    manifest = fetch_corpus(Path(args.dest), utterances=args.utterances, url=args.url)
    total_s = sum(float(u["seconds"]) for u in manifest["utterances"])
    print(
        f"corpus -> {args.dest}: {len(manifest['utterances'])} utterances, "
        f"{total_s:.1f} s of speech, {manifest['licence']}"
    )


if __name__ == "__main__":
    main()
