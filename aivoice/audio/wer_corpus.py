"""Real-speech WER corpus: recordings with published reference transcripts.

A word error rate is only meaningful against what was actually said, so nothing
here invents a transcript: every reference comes from the corpus itself.
``scripts/fetch_wer_corpus.py`` streams LibriSpeech *dev-clean* (OpenSLR 12,
CC BY 4.0) into a git-ignored directory and writes a manifest with the
citation; ``scripts/bench_wer_corpus.py`` mixes deterministic noise at a known
SNR, runs a real faster-whisper model, and scores raw versus denoised audio.

The *noise* is synthetic and seeded; the *speech* and its *transcript* are real,
so the WER is a real WER, and every report can name the model that produced it.

Citation: Panayotov, V., Chen, G., Povey, D. and Khudanpur, S. (2015).
"LibriSpeech: an ASR corpus based on public domain audio books," ICASSP 2015.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .noizeus import edit_distance, normalize

CORPUS_URL = "https://www.openslr.org/resources/12/dev-clean.tar.gz"
CORPUS_LICENCE = "CC BY 4.0"
CORPUS_CITATION = (
    "Panayotov, Chen, Povey and Khudanpur (2015), LibriSpeech, ICASSP 2015"
)
# SNR levels (dB) the assignment fixes; negative = noise louder than speech.
SNR_LEVELS: tuple[float, ...] = (-10.0, -5.0, 0.0, 5.0, 10.0, 15.0, 20.0)
NOISE_KINDS: tuple[str, ...] = ("pink", "white", "babble")
SAMPLE_RATE = 16_000


class CorpusMissingError(RuntimeError):
    """The real corpus (or a reference in it) is absent."""

    def __init__(self, message: str, hint: str = "") -> None:
        super().__init__(message)
        self.hint = hint

    def __str__(self) -> str:
        message = super().__str__()
        return f"{message}\n  hint: {self.hint}" if self.hint else message


@dataclass(frozen=True)
class Utterance:
    id: str
    wav: str
    reference: str
    speaker: str = ""
    seconds: float = 0.0


@dataclass(frozen=True)
class CorpusManifest:
    source: str
    licence: str
    citation: str
    utterances: tuple[Utterance, ...]
    extra: dict = field(default_factory=dict)

    def as_dict(self) -> dict[str, object]:
        return {
            "source": self.source,
            "licence": self.licence,
            "citation": self.citation,
            "utterances": [
                {
                    "id": u.id,
                    "wav": u.wav,
                    "reference": u.reference,
                    "speaker": u.speaker,
                    "seconds": u.seconds,
                }
                for u in self.utterances
            ],
        }


def load_corpus(directory: str | Path) -> CorpusManifest:
    """Read ``manifest.json`` and refuse a corpus without real transcripts."""
    root = Path(directory)
    manifest_path = root / "manifest.json"
    if not manifest_path.exists():
        raise CorpusMissingError(
            f"no corpus manifest at {manifest_path}",
            f"fetch the real corpus with `python scripts/fetch_wer_corpus.py --dest {root}`",
        )
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CorpusMissingError(f"unreadable corpus manifest {manifest_path}: {exc}") from exc
    raw = data.get("utterances")
    if not isinstance(raw, list) or not raw:
        raise CorpusMissingError(f"{manifest_path} lists no utterances")
    utterances: list[Utterance] = []
    for item in raw:
        if not isinstance(item, dict):
            raise CorpusMissingError(f"{manifest_path}: an utterance is not an object")
        reference = str(item.get("reference") or "").strip()
        if not reference:
            raise CorpusMissingError(
                f"{manifest_path}: utterance {item.get('id')!r} has no reference transcript"
            )
        wav = str(item.get("wav") or "")
        if not wav or not (root / wav).exists():
            raise CorpusMissingError(
                f"{manifest_path}: missing audio {wav!r} for {item.get('id')!r}"
            )
        utterances.append(
            Utterance(
                id=str(item.get("id") or Path(wav).stem),
                wav=wav,
                reference=reference,
                speaker=str(item.get("speaker") or ""),
                seconds=float(item.get("seconds") or 0.0),
            )
        )
    return CorpusManifest(
        source=str(data.get("source") or CORPUS_URL),
        licence=str(data.get("licence") or CORPUS_LICENCE),
        citation=str(data.get("citation") or CORPUS_CITATION),
        utterances=tuple(utterances),
        extra={"path": str(root)},
    )


def read_utterance(root: str | Path, utt: Utterance, *, sample_rate: int = SAMPLE_RATE):
    """Read one corpus file as mono float32 at ``sample_rate``."""
    from .io import read_wav

    audio, sr = read_wav(Path(root) / utt.wav, target_rate=sample_rate)
    return np.asarray(audio, dtype=np.float32).reshape(-1), int(sr)


def deterministic_noise(
    n: int,
    *,
    sample_rate: int = SAMPLE_RATE,
    seed: int = 20251203,
    kind: str = "pink",
) -> np.ndarray:
    """Seeded, unit-RMS noise so a run can be repeated byte for byte.

    Three synthetic spectra, because a denoiser that only meets white noise is
    not representative: ``white`` is flat and the easiest case, ``pink`` falls
    at -3 dB/octave (fans, road noise) and ``babble`` is several modulated
    bands summed, the closest cheap approximation of competing voices. All three
    are seeded and documented as synthetic; the speech and transcripts stay
    real, so the WER is still a real WER.
    """
    rng = np.random.default_rng(seed)
    count = int(n)
    white = rng.normal(0.0, 1.0, count).astype(np.float64)
    if kind == "white":
        mixed = white
    elif kind == "pink":
        # A one-pole low-pass mixes in correlated low-frequency content.
        low = np.empty_like(white)
        acc = 0.0
        for i, sample in enumerate(white):
            acc = 0.98 * acc + 0.02 * sample
            low[i] = acc
        mixed = 0.7 * white + 3.0 * low
    elif kind == "babble":
        # Six decorrelated narrow bands, each modulated at a different rate, so
        # the result has the syllabic envelope of speech-shaped noise.
        voiced = np.zeros_like(white)
        for k in range(6):
            band = rng.normal(0.0, 1.0, count)
            rate = 2.0 + 1.5 * k
            t = np.arange(count) / float(sample_rate)
            envelope = 0.55 + 0.45 * np.abs(np.sin(math.pi * rate * t + k))
            voiced += band * envelope
        mixed = voiced
    else:
        raise ValueError(f"unknown noise kind {kind!r}; use one of {NOISE_KINDS}")
    rms = math.sqrt(float(np.mean(mixed * mixed)) + 1e-12)
    return (mixed / rms).astype(np.float32)


def measure_snr_db(speech: np.ndarray, noise: np.ndarray) -> float:
    """Actual speech/noise power ratio of a mix (dB), to check the target."""
    s = float(np.mean(np.asarray(speech, dtype=np.float64) ** 2)) + 1e-20
    n = float(np.mean(np.asarray(noise, dtype=np.float64) ** 2)) + 1e-20
    return 10.0 * math.log10(s / n)


def edit_ops(reference: str, hypothesis: str) -> dict[str, int]:
    """Word-level Levenshtein alignment split into substitution/deletion/insertion."""
    ref = normalize(reference)
    hyp = normalize(hypothesis)
    rows, cols = len(ref) + 1, len(hyp) + 1
    cost = [[0] * cols for _ in range(rows)]
    for i in range(rows):
        cost[i][0] = i
    for j in range(cols):
        cost[0][j] = j
    for i in range(1, rows):
        for j in range(1, cols):
            cost[i][j] = min(
                cost[i - 1][j] + 1,  # deletion
                cost[i][j - 1] + 1,  # insertion
                cost[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]),  # substitution
            )
    subs = dels = inss = 0
    i, j = len(ref), len(hyp)
    while i or j:
        if i and j and ref[i - 1] == hyp[j - 1] and cost[i][j] == cost[i - 1][j - 1]:
            i, j = i - 1, j - 1
        elif i and j and cost[i][j] == cost[i - 1][j - 1] + 1:
            subs += 1
            i, j = i - 1, j - 1
        elif i and cost[i][j] == cost[i - 1][j] + 1:
            dels += 1
            i -= 1
        else:
            inss += 1
            j -= 1
    return {
        "reference_words": len(ref),
        "substitutions": subs,
        "deletions": dels,
        "insertions": inss,
        "errors": subs + dels + inss,
        "distance": edit_distance(ref, hyp),
    }


def corpus_wer(scores: list[dict[str, int]]) -> float:
    """Micro-averaged WER: total word errors over total reference words."""
    words = sum(int(s["reference_words"]) for s in scores)
    errors = sum(int(s["errors"]) for s in scores)
    if words == 0:
        return 0.0
    return errors / words


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


__all__ = [
    "CORPUS_CITATION",
    "CORPUS_LICENCE",
    "CORPUS_URL",
    "NOISE_KINDS",
    "SAMPLE_RATE",
    "SNR_LEVELS",
    "CorpusManifest",
    "CorpusMissingError",
    "Utterance",
    "corpus_wer",
    "deterministic_noise",
    "edit_ops",
    "load_corpus",
    "measure_snr_db",
    "read_utterance",
    "text_sha256",
]
