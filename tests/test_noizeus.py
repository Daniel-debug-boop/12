"""Offline tests for real-NOIZEUS wiring: names, references, WER and fetching.

No network and no corpus download: the archives below are tiny synthetic WAVs
that carry the real naming convention, which is all the harness reads.
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import pytest

from aivoice.audio import noizeus
from aivoice.audio.noizeus import (
    DEFAULT_ARCHIVES,
    SENTENCES,
    align,
    archive_name,
    archive_url,
    download,
    edit_distance,
    normalize,
    parse_clip,
    reference_for,
    word_error_rate,
)
from aivoice.audio.sim import resolve_source

SR = 16_000


def _wav_bytes(audio: np.ndarray, sr: int = SR) -> bytes:
    import soundfile as sf

    buf = io.BytesIO()
    sf.write(buf, audio, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def _noizeus_zip(path: Path, members: dict[str, np.ndarray]) -> Path:
    with zipfile.ZipFile(path, "w") as zf:
        for name, audio in members.items():
            zf.writestr(name, _wav_bytes(audio))
    return path


# --------------------------------------------------------------------------- #
# Naming
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("name", "sid", "noise", "snr", "clean"),
    [
        ("sp01.wav", "sp01", None, None, True),
        ("clean/sp07.wav", "sp07", None, None, True),
        ("sp05_babble_sn5.wav", "sp05", "babble", 5, False),
        ("0dB/sp12_car_sn0.wav", "sp12", "car", 0, False),
        ("15dB/sp30_street_sn15.wav", "sp30", "street", 15, False),
        ("zip:babble_5dB.zip/sp09_babble_sn5.wav", "sp09", "babble", 5, False),
        ("SP21_BABBLE_SN10.WAV", "sp21", "babble", 10, False),
    ],
)
def test_parse_clip_reads_the_published_naming(name, sid, noise, snr, clean):
    clip = parse_clip(name)
    assert clip is not None
    assert clip.sentence_id == sid
    assert clip.noise == noise
    assert clip.snr_db == snr
    assert clip.clean is clean
    assert clip.reference == SENTENCES[sid]
    assert clip.as_dict()["clean"] is clean


@pytest.mark.parametrize("name", ["sp31.wav", "clean.wav", "noise.wav", "sp01.wav.bak", "readme.txt"])
def test_parse_clip_ignores_files_that_are_not_noizeus_sentences(name):
    assert parse_clip(name) is None


def test_transcripts_cover_the_thirty_published_sentences():
    assert len(SENTENCES) == 30
    assert sorted(SENTENCES) == [f"sp{i:02d}" for i in range(1, 31)]
    assert all(text and text[0].isupper() for text in SENTENCES.values())
    assert reference_for("sp17_babble_sn0.wav") == "The lazy cow lay in the cool grass."
    assert reference_for("synthetic:120s") is None


def test_archive_names_and_urls_follow_the_server_layout():
    assert archive_name(None) == "clean.zip"
    assert archive_name("babble", 5) == "babble_5dB.zip"
    assert archive_name("station", 15) == "station_15dB.zip"
    assert archive_url("street_10dB.zip") == f"{noizeus.BASE_URL}/street_10dB.zip"
    assert "clean.zip" in DEFAULT_ARCHIVES and len(DEFAULT_ARCHIVES) == 4
    with pytest.raises(ValueError):
        archive_name("music", 5)
    with pytest.raises(ValueError):
        archive_name("babble", 7)
    with pytest.raises(ValueError):
        archive_url("clean.tar.gz")


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #
def test_normalize_lowercases_strips_punctuation_and_expands_contractions():
    assert normalize("Let's all join, as we sing!") == ["let", "us", "all", "join", "as", "we", "sing"]
    assert normalize("  430  ") == ["430"]
    assert normalize("") == []


def test_word_error_rate_is_zero_for_an_exact_match_and_punctuation_insensitive():
    ref = "The birch canoe slid on the smooth planks."
    assert word_error_rate(ref, "the birch canoe slid on the smooth planks") == 0.0
    assert align(ref, "The birch canoe slid on the smooth planks!")["errors"] == 0


def test_word_error_rate_counts_substitutions_insertions_and_deletions():
    ref = "a b c d"
    assert edit_distance(["a", "b", "c", "d"], ["a", "x", "c", "d"]) == 1
    assert edit_distance(["a", "b"], ["a", "b", "c"]) == 1
    assert edit_distance(["a", "b", "c"], ["a", "c"]) == 1
    assert word_error_rate(ref, "a b c d") == 0.0
    assert word_error_rate(ref, "a b c") == 0.25
    assert word_error_rate(ref, "") == 1.0
    assert word_error_rate("", "") == 0.0


def test_align_reports_the_numbers_the_harness_writes():
    report = align(
        "the quarterly review is scheduled for tuesday at four thirty",
        "the quarterly review is scheduled for tuesday at 430",
    )
    assert report["reference_words"] == 10
    # "four thirty" -> "430" is one substitution plus one deletion.
    assert report["errors"] == 2
    assert report["wer"] == 0.2
    assert report["hypothesis"].endswith("430")


# --------------------------------------------------------------------------- #
# Fetching
# --------------------------------------------------------------------------- #
def test_download_writes_each_archive_once(tmp_path: Path, monkeypatch):
    calls: list[str] = []

    def fake_urlopen(request, timeout=0):
        calls.append(request.full_url)
        # BytesIO is both a context manager and a ``.read()``-able response.
        return io.BytesIO(b"PK\x03\x04not-a-real-zip")

    monkeypatch.setattr(noizeus.urllib.request, "urlopen", fake_urlopen)
    saved = download(tmp_path, ("clean.zip", "babble_5dB.zip"))
    assert [p.name for p in saved] == ["clean.zip", "babble_5dB.zip"]
    assert (tmp_path / "clean.zip").read_bytes().startswith(b"PK")
    assert not list(tmp_path.glob("*.part"))
    assert calls[0].endswith("/noizeus/clean.zip")

    # A second call keeps the file and does not hit the network again.
    again = download(tmp_path, ("clean.zip",))
    assert again[0] == saved[0]
    assert len(calls) == 2


def test_download_failure_raises_and_leaves_no_partial_file(tmp_path: Path, monkeypatch):
    def boom(request, timeout=0):
        raise OSError("network down")

    monkeypatch.setattr(noizeus.urllib.request, "urlopen", boom)
    with pytest.raises(OSError, match="network down"):
        download(tmp_path, ("street_10dB.zip",))
    assert list(tmp_path.iterdir()) == []


# --------------------------------------------------------------------------- #
# Harness pickup
# --------------------------------------------------------------------------- #
def test_resolve_source_picks_the_requested_noizeus_sentence_from_a_noisy_zip(tmp_path: Path):
    archive = _noizeus_zip(
        tmp_path / "babble_5dB.zip",
        {
            "5dB/sp01_babble_sn5.wav": np.full(SR, 0.05, np.float32),
            "5dB/sp07_babble_sn5.wav": np.full(SR, 0.2, np.float32),
        },
    )
    default_audio, default_label = resolve_source(tmp_path, sample_rate=SR)
    assert default_label.endswith("sp01_babble_sn5.wav")
    assert float(np.max(np.abs(default_audio))) == pytest.approx(0.05, abs=0.01)

    wanted_audio, wanted_label = resolve_source(tmp_path, sample_rate=SR, prefer="sp07")
    assert wanted_label.endswith("sp07_babble_sn5.wav")
    assert float(np.max(np.abs(wanted_audio))) == pytest.approx(0.2, abs=0.01)
    assert parse_clip(wanted_label) is not None
    assert archive.exists()

    # A missing preference falls back to the first usable member, not an error.
    fallback_audio, fallback_label = resolve_source(tmp_path, sample_rate=SR, prefer="sp22")
    assert len(fallback_audio) == len(default_audio)
    assert fallback_label.endswith("sp01_babble_sn5.wav")
