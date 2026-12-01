"""Open-source audio corpus for the real-world reliability benchmark.

This module is the single place that knows *where* the benchmark audio comes
from.  Everything else (the harness, the tests, the docs) consumes the
manifest it produces, so adding a new condition is a one-line change here and
the licence/attribution travels with the file.

Sources
-------
* **NOIZEUS** (Hu & Loizou, 2007) -- 8 real noises at 0/5/10/15 dB over 30
  IEEE sentences.  Free for non-commercial research use; cite the paper.
  Fetched through :mod:`aivoice.audio.noizeus`.
* **MS-SNSD** (Microsoft, MIT) -- 14 noise types, CC0 Freesound clips plus
  DEMAND, including ``AirConditioner`` (fan) and ``Babble`` (overlapping
  voices).  We take a handful of test clips directly from the repository.
* **Synthetic cadence** (this project) -- deterministic, no licence, used as
  the fallback when nothing else is available.

The corpus is *not* redistributed: :func:`fetch` downloads it on demand into a
directory the operator chooses (default ``content/bench``), which is git-ignored.
"""

from __future__ import annotations

import hashlib
import json
import logging
import urllib.request
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

log = logging.getLogger(__name__)

DEFAULT_BENCH_DIR = Path("content") / "bench"

# Each entry is one downloadable file.  ``condition`` is the canonical label the
# benchmark reports against; keep it stable once published.
@dataclass(frozen=True)
class BenchSource:
    name: str
    condition: str
    url: str
    license: str
    attribution: str
    filename: str

    def as_dict(self) -> dict[str, str]:
        return asdict(self)


# Small, representative picks: one clip per condition we care about.  Keeping
# the list short is deliberate -- the benchmark is about *consistency*, not
# volume, and a 30-second download beats a 30-gigabyte one.
BENCH_SOURCES: list[BenchSource] = [
    # NOIZEUS archives (fetched via aivoice.audio.noizeus.download, not here).
    # Listed for documentation/completeness only.
    BenchSource(
        name="noizeus-clean",
        condition="quiet",
        url="https://ecs.utdallas.edu/loizou/speech/noizeus/clean.zip",
        license="non-commercial research (Hu & Loizou 2007)",
        attribution="Hu, Y. and Loizou, P. (2007). Speech Communication, 49, 588-601.",
        filename="clean.zip",
    ),
    BenchSource(
        name="noizeus-street-10dB",
        condition="street",
        url="https://ecs.utdallas.edu/loizou/speech/noizeus/street_10dB.zip",
        license="non-commercial research (Hu & Loizou 2007)",
        attribution="Hu, Y. and Loizou, P. (2007). Speech Communication, 49, 588-601.",
        filename="street_10dB.zip",
    ),
    BenchSource(
        name="noizeus-babble-5dB",
        condition="overlapping_voices",
        url="https://ecs.utdallas.edu/loizou/speech/noizeus/babble_5dB.zip",
        license="non-commercial research (Hu & Loizou 2007)",
        attribution="Hu, Y. and Loizou, P. (2007). Speech Communication, 49, 588-601.",
        filename="babble_5dB.zip",
    ),
    BenchSource(
        name="noizeus-car-0dB",
        condition="car",
        url="https://ecs.utdallas.edu/loizou/speech/noizeus/car_0dB.zip",
        license="non-commercial research (Hu & Loizou 2007)",
        attribution="Hu, Y. and Loizou, P. (2007). Speech Communication, 49, 588-601.",
        filename="car_0dB.zip",
    ),
    # MS-SNSD (MIT, CC0 noise clips) -- direct raw files, small.
    BenchSource(
        name="ms-snsd-fan",
        condition="fan",
        url="https://raw.githubusercontent.com/microsoft/MS-SNSD/master/noise_test/AirConditioner_1.wav",
        license="MIT (MS-SNSD); noise clip CC0 (Freesound)",
        attribution="Microsoft MS-SNSD (MIT). Noise clip from Freesound (CC0).",
        filename="ms-snsd-fan.wav",
    ),
    BenchSource(
        name="ms-snsd-babble",
        condition="overlapping_voices",
        url="https://raw.githubusercontent.com/microsoft/MS-SNSD/master/noise_test/Babble_1.wav",
        license="MIT (MS-SNSD); noise clip CC0 (Freesound)",
        attribution="Microsoft MS-SNSD (MIT). Noise clip from Freesound (CC0).",
        filename="ms-snsd-babble.wav",
    ),
    BenchSource(
        name="ms-snsd-vacuum",
        condition="fan",
        url="https://raw.githubusercontent.com/microsoft/MS-SNSD/master/noise_test/VacuumCleaner_1.wav",
        license="MIT (MS-SNSD); noise clip CC0 (Freesound)",
        attribution="Microsoft MS-SNSD (MIT). Noise clip from Freesound (CC0).",
        filename="ms-snsd-vacuum.wav",
    ),
    BenchSource(
        name="ms-snsd-airport",
        condition="street",
        url="https://raw.githubusercontent.com/microsoft/MS-SNSD/master/noise_test/AirportAnnouncements_1.wav",
        license="MIT (MS-SNSD); noise clip CC0 (Freesound)",
        attribution="Microsoft MS-SNSD (MIT). Noise clip from Freesound (CC0).",
        filename="ms-snsd-airport.wav",
    ),
]

CONDITIONS = ("quiet", "street", "fan", "overlapping_voices", "car")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(
    dest: str | Path = DEFAULT_BENCH_DIR,
    *,
    sources: Iterable[BenchSource] = BENCH_SOURCES,
    overwrite: bool = False,
    timeout: float = 120.0,
) -> list[Path]:
    """Download the benchmark audio into ``dest``.  Existing files are kept."""
    target = Path(dest)
    target.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for src in sources:
        path = target / src.filename
        if path.exists() and not overwrite:
            log.info("bench audio %s already present", path)
            saved.append(path)
            continue
        request = urllib.request.Request(src.url, headers={"User-Agent": "aivoice-bench/1"})
        tmp = path.with_suffix(path.suffix + ".part")
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                tmp.write_bytes(response.read())
        except Exception as exc:
            tmp.unlink(missing_ok=True)
            raise OSError(f"cannot download {src.url}: {exc}") from exc
        tmp.replace(path)
        log.info("bench audio %s -> %s (%d bytes)", src.url, path, path.stat().st_size)
        saved.append(path)
    # Write a manifest so the licence travels with the data.
    manifest = target / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "sources": [s.as_dict() for s in sources],
                "files": [p.name for p in saved],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return saved


def load_manifest(dest: str | Path = DEFAULT_BENCH_DIR) -> dict[str, object] | None:
    path = Path(dest) / "manifest.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


__all__ = [
    "BENCH_SOURCES",
    "CONDITIONS",
    "DEFAULT_BENCH_DIR",
    "BenchSource",
    "fetch",
    "load_manifest",
    "sha256_file",
]