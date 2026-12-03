from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path

import pytest

from aivoice import download
from aivoice.download import Artifact
from aivoice.errors import ModelMissingError

PAYLOAD = b"aivoice-test-weights" * 64


def _artifact(tmp_path: Path, *, sha: str | None = None) -> Artifact:
    src = tmp_path / "remote.bin"
    src.write_bytes(PAYLOAD)
    return Artifact(
        group="stt",
        name="fixture",
        url=src.as_uri(),
        dest="fixture/model.bin",
        size=len(PAYLOAD),
        sha256=sha,
    )


def test_every_shipped_artifact_has_a_sha256_fingerprint() -> None:
    """A mirror must not be able to substitute any shipped file."""
    missing = [a.dest for a in download.ARTIFACTS if not a.sha256]
    assert not missing, f"no SHA-256 pin for: {sorted(missing)}"


def test_download_verifies_sha_and_is_idempotent(tmp_path: Path, monkeypatch) -> None:
    models = tmp_path / "models"
    monkeypatch.setattr(download, "MODELS_DIR", models)
    digest = hashlib.sha256(PAYLOAD).hexdigest()
    art = _artifact(tmp_path, sha=digest)

    assert download.download_one(art) is True
    assert (models / art.dest).read_bytes() == PAYLOAD
    assert download.download_one(art) is False  # already present


def test_checksum_mismatch_raises_and_leaves_no_file(tmp_path: Path, monkeypatch) -> None:
    models = tmp_path / "models"
    monkeypatch.setattr(download, "MODELS_DIR", models)
    art = _artifact(tmp_path, sha="f" * 64)
    with pytest.raises(ModelMissingError):
        download.download_one(art)
    assert not (models / art.dest).exists()


def test_verify_models_flags_size_mismatch(tmp_path: Path, monkeypatch) -> None:
    models = tmp_path / "models"
    monkeypatch.setattr(download, "MODELS_DIR", models)
    digest = hashlib.sha256(PAYLOAD).hexdigest()
    art = _artifact(tmp_path, sha=digest)
    monkeypatch.setattr(download, "ARTIFACTS", (art,))

    ok = download.verify_models()
    assert ok[0][1] is False  # missing

    dest = models / art.dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(PAYLOAD)
    assert download.verify_models()[0][1] is True

    dest.write_bytes(PAYLOAD[:-1])
    _name, passed, message = download.verify_models()[0]
    assert passed is False and "size" in message


def test_verify_models_can_ignore_other_tiers(tmp_path: Path, monkeypatch) -> None:
    models = tmp_path / "models"
    monkeypatch.setattr(download, "MODELS_DIR", models)
    digest = hashlib.sha256(PAYLOAD).hexdigest()
    gpu_only = replace(_artifact(tmp_path, sha=digest), tiers=frozenset({"gpu_ultra"}))
    monkeypatch.setattr(download, "ARTIFACTS", (gpu_only,))

    assert download.verify_models({"stt"}, tier="mid_tier") == []
    assert download.verify_models({"stt"}, tier="gpu_ultra")[0][1] is False
