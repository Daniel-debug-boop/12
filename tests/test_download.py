from __future__ import annotations

from aivoice import download


def test_default_download_excludes_optional_kokoro(monkeypatch, tmp_path):
    monkeypatch.setattr(download, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(download, "MANIFEST", tmp_path / "manifest.json")
    selected = []
    monkeypatch.setattr(
        download, "download_one", lambda artifact, **kwargs: selected.append(artifact.group)
    )

    download.download_all(accepted_terms=True)

    assert "tts" in selected
    assert "kokoro" not in selected


def test_kokoro_download_is_an_explicit_group(monkeypatch, tmp_path):
    monkeypatch.setattr(download, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(download, "MANIFEST", tmp_path / "manifest.json")
    selected = []
    monkeypatch.setattr(
        download, "download_one", lambda artifact, **kwargs: selected.append(artifact.group)
    )

    download.download_all(only="kokoro")

    assert set(selected) == {"kokoro"}
