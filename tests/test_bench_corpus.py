"""Offline tests for the open-source benchmark audio fetcher."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from aivoice.audio import bench_corpus


def test_sources_have_required_fields():
    for src in bench_corpus.BENCH_SOURCES:
        assert src.name and src.condition and src.url and src.license and src.filename
        assert src.condition in bench_corpus.CONDITIONS


def test_fetch_writes_manifest_and_keeps_existing(tmp_path: Path, monkeypatch):
    def fake_urlopen(request, timeout=0):
        return io.BytesIO(b"RIFF" + b"\x00" * 16)

    monkeypatch.setattr(bench_corpus.urllib.request, "urlopen", fake_urlopen)
    saved = bench_corpus.fetch(tmp_path, sources=bench_corpus.BENCH_SOURCES[:2], overwrite=False)
    assert len(saved) == 2
    manifest = tmp_path / "manifest.json"
    assert manifest.exists()
    data = json.loads(manifest.read_text())
    assert len(data["sources"]) == 2
    assert len(data["files"]) == 2

    # Second call keeps files and does not re-download.
    calls = {"n": 0}

    def counting(request, timeout=0):
        calls["n"] += 1
        return io.BytesIO(b"RIFF")

    monkeypatch.setattr(bench_corpus.urllib.request, "urlopen", counting)
    again = bench_corpus.fetch(tmp_path, sources=bench_corpus.BENCH_SOURCES[:2])
    assert again == saved
    assert calls["n"] == 0


def test_fetch_failure_raises_and_no_partial(tmp_path: Path, monkeypatch):
    def boom(request, timeout=0):
        raise OSError("network down")

    monkeypatch.setattr(bench_corpus.urllib.request, "urlopen", boom)
    with pytest.raises(OSError, match="network down"):
        bench_corpus.fetch(tmp_path, sources=[bench_corpus.BENCH_SOURCES[0]])
    assert not list(tmp_path.glob("*.part"))


def test_load_manifest_missing(tmp_path: Path):
    assert bench_corpus.load_manifest(tmp_path) is None