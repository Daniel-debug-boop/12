"""Real NOIZEUS corpus support: file naming, reference text, WER, fetcher.

NOIZEUS (Hu & Loizou, 2007) is 30 IEEE sentences from six speakers, mixed with
eight real-world noises at 0/5/10/15 dB SNR.  The corpus is free for
non-commercial research use and is **not** redistributed here: every helper
reads a file the operator already has, or downloads one when asked to.

Wiring a real corpus into the stress harness needs three things this module
provides:

* :func:`parse_clip` - the naming convention (``sp07_babble_sn5.wav`` and
  ``clean/sp07.wav``) tells us sentence, noise and SNR without metadata files;
* :data:`SENTENCES` - the published transcript of each sentence, so a run can
  be scored instead of merely measured;
* :func:`word_error_rate` - the score, with the standard normalisation.

Citation: Hu, Y. and Loizou, P. (2007). "Subjective evaluation and comparison of
speech enhancement algorithms," Speech Communication, 49, 588-601.
"""

from __future__ import annotations

import logging
import re
import urllib.error
import urllib.request
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)

BASE_URL = "https://ecs.utdallas.edu/loizou/speech/noizeus"
NOISES = (
    "babble",
    "car",
    "exhibition",
    "restaurant",
    "street",
    "airport",
    "station",
    "train",
)
SNRS = (0, 5, 10, 15)
DEFAULT_ARCHIVES = ("clean.zip", "babble_5dB.zip", "street_10dB.zip", "car_0dB.zip")

# The IEEE sentence list, as published with NOIZEUS (table1.htm).
SENTENCES: dict[str, str] = {
    "sp01": "The birch canoe slid on the smooth planks.",
    "sp02": "He knew the skill of the great young actress.",
    "sp03": "Her purse was full of useless trash.",
    "sp04": "Read verse out loud for pleasure.",
    "sp05": "Wipe the grease off his dirty face.",
    "sp06": "Men strive but seldom get rich.",
    "sp07": "We find joy in the simplest things.",
    "sp08": "Hedge apples may stain your hands green.",
    "sp09": "Hurdle the pit with the aid of a long pole.",
    "sp10": "The sky that morning was clear and bright blue.",
    "sp11": "He wrote down a long list of items.",
    "sp12": "The drip of the rain made a pleasant sound.",
    "sp13": "Smoke poured out of every crack.",
    "sp14": "Hats are worn to tea and not to dinner.",
    "sp15": "The clothes dried on a thin wooden rack.",
    "sp16": "The stray cat gave birth to kittens.",
    "sp17": "The lazy cow lay in the cool grass.",
    "sp18": "The friendly gang left the drug store.",
    "sp19": "We talked of the sideshow in the circus.",
    "sp20": "The set of china hit the floor with a crash.",
    "sp21": "Clams are small, round, soft and tasty.",
    "sp22": "The line where the edges join was clean.",
    "sp23": "Stop whistling and watch the boys march.",
    "sp24": "A cruise in warm waters in a sleek yacht is fun.",
    "sp25": "A good book informs of what we ought to know.",
    "sp26": "She has a smart way of wearing clothes.",
    "sp27": "Bring your best compass to the third class.",
    "sp28": "The club rented the rink for the fifth night.",
    "sp29": "The flint sputtered and lit a pine torch.",
    "sp30": "Let's all join as we sing the last chorus.",
}

_NAME_RE = re.compile(
    r"(?P<sid>sp\d{2})(?:_(?P<noise>[a-z]+)_sn(?P<snr>-?\d+))?\.wav$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class NoizeusClip:
    """One WAV from a NOIZEUS archive (clean or noisy)."""

    sentence_id: str
    noise: str | None = None
    snr_db: int | None = None
    member: str = ""

    @property
    def clean(self) -> bool:
        return self.noise is None

    @property
    def reference(self) -> str:
        return SENTENCES[self.sentence_id]

    def as_dict(self) -> dict[str, object]:
        return {
            "sentence_id": self.sentence_id,
            "noise": self.noise,
            "snr_db": self.snr_db,
            "clean": self.clean,
            "member": self.member,
        }


def parse_clip(name: str | Path) -> NoizeusClip | None:
    """Parse ``sp05_babble_sn5.wav`` / ``clean/sp05.wav``; None if not NOIZEUS."""
    text = str(name).replace("\\", "/")
    leaf = text.rsplit("/", 1)[-1]
    match = _NAME_RE.search(leaf)
    if match is None:
        return None
    sid = match.group("sid").lower()
    if sid not in SENTENCES:
        return None
    noise = match.group("noise")
    snr = match.group("snr")
    return NoizeusClip(
        sentence_id=sid,
        noise=noise.lower() if noise else None,
        snr_db=int(snr) if snr is not None else None,
        member=text,
    )


def archive_name(noise: str | None, snr_db: int | None = None) -> str:
    """``("babble", 5)`` -> ``"babble_5dB.zip"``; clean -> ``"clean.zip"``."""
    if noise is None:
        return "clean.zip"
    if noise not in NOISES:
        raise ValueError(f"unknown NOIZEUS noise: {noise!r} (expected one of {NOISES})")
    if snr_db not in SNRS:
        raise ValueError(f"unknown NOIZEUS SNR: {snr_db!r} (expected one of {SNRS})")
    return f"{noise}_{snr_db}dB.zip"


def archive_url(name: str) -> str:
    """Absolute URL for an archive on the UTD server."""
    if not name.lower().endswith(".zip"):
        raise ValueError(f"not an archive name: {name!r}")
    return f"{BASE_URL}/{name}"


def reference_for(source: str | Path) -> str | None:
    """Reference sentence for a path, archive member label or file name."""
    clip = parse_clip(source)
    return clip.reference if clip is not None else None


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #
# Unicode words: Urdu/Devanagari must survive normalisation. The old
# `[a-z0-9']+` silently dropped every non-Latin token, so an Urdu reference and
# hypothesis both became empty and `corpus_wer` reported 0.0 - a fake perfect
# score instead of a measurement.
_TOKEN_RE = re.compile(r"[^\W_]+(?:['’][^\W_]+)*", re.UNICODE)
_CONTRACTIONS = {
    "let's": "let us",
    "it's": "it is",
    "don't": "do not",
    "can't": "cannot",
    "won't": "will not",
    "i'm": "i am",
}


def normalize(text: str) -> list[str]:
    """Lowercase, keep words/numbers, expand the contractions NOIZEUS uses."""
    tokens: list[str] = []
    for token in _TOKEN_RE.findall((text or "").lower()):
        tokens.extend(_CONTRACTIONS.get(token, token).split())
    return tokens


def edit_distance(reference: list[str], hypothesis: list[str]) -> int:
    """Levenshtein distance over word tokens."""
    if not reference:
        return len(hypothesis)
    if not hypothesis:
        return len(reference)
    previous = list(range(len(hypothesis) + 1))
    for i, ref_word in enumerate(reference, start=1):
        current = [i]
        for j, hyp_word in enumerate(hypothesis, start=1):
            current.append(
                min(
                    previous[j] + 1,  # deletion
                    current[j - 1] + 1,  # insertion
                    previous[j - 1] + (ref_word != hyp_word),  # substitution
                )
            )
        previous = current
    return previous[-1]


def word_error_rate(reference: str, hypothesis: str) -> float:
    """Word error rate in ``[0, 1+]``; 0.0 for an exact match."""
    ref = normalize(reference)
    hyp = normalize(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    return edit_distance(ref, hyp) / len(ref)


def align(reference: str, hypothesis: str) -> dict[str, object]:
    """WER plus the token edit counts behind it, for a report."""
    ref = normalize(reference)
    hyp = normalize(hypothesis)
    distance = edit_distance(ref, hyp)
    return {
        "reference": " ".join(ref),
        "hypothesis": " ".join(hyp),
        "reference_words": len(ref),
        "errors": distance,
        "wer": round(distance / len(ref), 3) if ref else 0.0,
    }


# --------------------------------------------------------------------------- #
# Fetching
# --------------------------------------------------------------------------- #
def download(
    dest: str | Path,
    archives: Iterable[str] = DEFAULT_ARCHIVES,
    *,
    timeout: float = 120.0,
    overwrite: bool = False,
) -> list[Path]:
    """Download NOIZEUS archives into ``dest``; existing files are kept.

    NOIZEUS is free for non-commercial research use.  Check its terms before
    using it for anything shipped, and cite Hu & Loizou (2007).
    """
    target = Path(dest)
    target.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for name in archives:
        path = target / name
        if path.exists() and not overwrite:
            log.info("NOIZEUS %s already present", path)
            saved.append(path)
            continue
        url = archive_url(name)
        tmp = path.with_suffix(path.suffix + ".part")
        request = urllib.request.Request(url, headers={"User-Agent": "aivoice-noizeus/1"})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                tmp.write_bytes(response.read())
        except (urllib.error.URLError, OSError) as exc:
            tmp.unlink(missing_ok=True)
            raise OSError(f"cannot download {url}: {exc}") from exc
        tmp.replace(path)
        log.info("NOIZEUS %s -> %s (%d bytes)", url, path, path.stat().st_size)
        saved.append(path)
    return saved


__all__ = [
    "BASE_URL",
    "DEFAULT_ARCHIVES",
    "NOISES",
    "SENTENCES",
    "SNRS",
    "NoizeusClip",
    "align",
    "archive_name",
    "archive_url",
    "download",
    "edit_distance",
    "normalize",
    "parse_clip",
    "reference_for",
    "word_error_rate",
]
