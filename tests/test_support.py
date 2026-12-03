from __future__ import annotations

import json
import zipfile
from pathlib import Path

from aivoice.config import Config
from aivoice.support import _redact, _redact_yaml, collect, write_bundle


def test_redact_blanks_secret_like_keys() -> None:
    payload = {
        "api_key": "sk-live-123",
        "HF_TOKEN": "hf_secret",
        "nested": {"password": "hunter2", "voice": "joe"},
        "items": [{"secret": "x"}],
        "sample_rate": 16000,
    }
    out = _redact(payload)
    assert out["api_key"] == "<redacted>"
    assert out["HF_TOKEN"] == "<redacted>"
    assert out["nested"]["password"] == "<redacted>"
    assert out["nested"]["voice"] == "joe"
    assert out["items"][0]["secret"] == "<redacted>"
    assert out["sample_rate"] == 16000


def test_redact_yaml_keeps_structure() -> None:
    text = "audio:\n  api_key: abc\n  channels: 1\n"
    out = _redact_yaml(text)
    assert "api_key: <redacted>" in out
    assert "channels: 1" in out


def test_collect_has_versions_and_no_audio() -> None:
    data = collect(Config())
    assert data["aivoice_version"]
    assert "python" in data
    assert isinstance(data["doctor"], list)
    assert "packages" in data
    # no top-level keys that could carry speech itself
    assert "audio" not in data
    assert "transcript" not in data
    assert "recordings" not in data


def test_collect_checks_models_for_the_active_config(monkeypatch) -> None:
    from aivoice import cli, download

    cfg = Config()
    recorded: dict = {}

    def fake_present(config=None, *, tier=None):
        recorded["cfg"] = config
        return True

    monkeypatch.setattr(download, "models_present", fake_present)
    monkeypatch.setattr(cli, "_doctor_checks", lambda cfg: [])

    data = collect(cfg)

    assert data["models_present"] is True
    assert recorded["cfg"] is cfg


def test_bundle_is_a_zip_with_diagnostics(tmp_path: Path) -> None:
    dest = tmp_path / "bundle.zip"
    path = write_bundle(Config(), dest)
    assert path == dest
    with zipfile.ZipFile(path) as zf:
        names = zf.namelist()
        assert "diagnostics.json" in names
        assert "README.txt" in names
        assert "config.redacted.yaml" in names
        assert not [n for n in names if n.endswith((".wav", ".mp3", ".log"))]
        payload = json.loads(zf.read("diagnostics.json"))
        assert payload["aivoice_version"]
