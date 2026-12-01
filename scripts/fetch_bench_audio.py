#!/usr/bin/env python3
"""Download the open-source audio used by the real-world reliability benchmark.

Usage
-----
    python scripts/fetch_bench_audio.py [--dest content/bench] [--overwrite]

The audio is free for research use (NOIZEUS: non-commercial research; MS-SNSD:
MIT with CC0 noise clips).  See aivoice/audio/bench_corpus.py and
docs/AUDIO_RELIABILITY.md for licences and attribution.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from aivoice.audio.bench_corpus import DEFAULT_BENCH_DIR, fetch


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", default=str(DEFAULT_BENCH_DIR), help="destination directory")
    parser.add_argument("--overwrite", action="store_true", help="re-download existing files")
    args = parser.parse_args(argv)
    saved = fetch(args.dest, overwrite=args.overwrite)
    print(f"downloaded {len(saved)} file(s) into {args.dest}")
    for p in saved:
        print(f"  {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())