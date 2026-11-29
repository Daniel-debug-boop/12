"""Model terms gate: the LLM weights are not MIT and must be acknowledged."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from aivoice import cli, download
from aivoice.download import ModelTermsError


@pytest.fixture(autouse=True)
def _isolated(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(download, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(download, "MANIFEST", tmp_path / "models" / "manifest.json")
    monkeypatch.setattr(download, "download_one", lambda artifact, **kw: True)
    return tmp_path


def test_llm_download_is_refused_until_terms_are_accepted(tmp_path: Path):
    with pytest.raises(ModelTermsError, match="Gemma Terms"):
        download.download_all(only="llm", root=tmp_path)
    assert not download.terms_ack_path(tmp_path).exists()


def test_accepting_terms_records_the_acknowledgment(tmp_path: Path):
    download.download_all(only="llm", accepted_terms=True, root=tmp_path)
    path = download.terms_ack_path(tmp_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["terms_url"] == download.GEMMA_TERMS_URL
    assert payload["version"] == download.TERMS_ACK_VERSION
    assert payload["accepted_at"].endswith("Z")
    assert download.terms_accepted(tmp_path) is True


def test_acceptance_is_remembered_for_later_downloads(tmp_path: Path):
    download.record_terms_acceptance(root=tmp_path)
    download.download_all(only="llm", root=tmp_path)  # no exception


def test_groups_without_gemma_weights_need_no_acknowledgment(tmp_path: Path):
    download.download_all(only="stt", root=tmp_path)
    assert not download.terms_ack_path(tmp_path).exists()


def test_corrupt_acknowledgment_is_not_trusted(tmp_path: Path):
    path = download.terms_ack_path(tmp_path)
    path.parent.mkdir(parents=True)
    path.write_text("{not json", encoding="utf-8")
    assert download.terms_accepted(tmp_path) is False


def test_cli_flag_accepts_and_downloads(tmp_path: Path, monkeypatch, capsys):
    monkeypatch.setattr(download, "terms_ack_path", lambda root=None: tmp_path / "ack.json")
    assert cli.main(["download", "--only", "llm", "--accept-model-terms"]) == 0
    assert (tmp_path / "ack.json").exists()


def test_cli_without_the_flag_reports_the_hint(tmp_path: Path, monkeypatch, capsys):
    monkeypatch.setattr(download, "terms_ack_path", lambda root=None: tmp_path / "ack.json")
    assert cli.main(["download", "--only", "llm"]) == 1
    err = capsys.readouterr().err
    assert "Gemma Terms" in err and "--accept-model-terms" in err
