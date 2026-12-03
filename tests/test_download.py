from __future__ import annotations

from types import SimpleNamespace

from aivoice import cli, download
from aivoice.config import Config


def _selected_groups(monkeypatch, tmp_path, cfg: Config) -> list[str]:
    """Groups a bare `aivoice download` would fetch for ``cfg``."""
    monkeypatch.setattr(download, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(download, "load_config", lambda: cfg)
    selected: list[str] = []
    monkeypatch.setattr(
        download, "download_one", lambda artifact, **kwargs: selected.append(artifact.group)
    )

    download.download_all()
    return selected


def test_default_download_follows_a_piper_config(monkeypatch, tmp_path):
    selected = _selected_groups(monkeypatch, tmp_path, Config())

    assert "tts" in selected
    assert "kokoro" not in selected


def test_a_disabled_backend_is_not_downloaded(monkeypatch, tmp_path):
    cfg = Config()
    cfg.llm.enabled = False

    assert "llm" not in _selected_groups(monkeypatch, tmp_path, cfg)


def test_a_kokoro_config_downloads_kokoro_instead_of_piper(monkeypatch, tmp_path):
    cfg = Config()
    cfg.tts.backend = "kokoro"

    selected = _selected_groups(monkeypatch, tmp_path, cfg)

    assert "kokoro" in selected
    assert "tts" not in selected


def test_passthrough_config_downloads_nothing(monkeypatch, tmp_path):
    cfg = Config()
    cfg.runtime.mode = "passthrough"
    monkeypatch.setattr(download, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(download, "load_config", lambda: cfg)
    selected: list = []
    monkeypatch.setattr(download, "download_one", lambda *a, **k: selected.append(a))

    assert download.download_all() == {}
    assert selected == []


def test_kokoro_download_is_an_explicit_group(monkeypatch, tmp_path):
    monkeypatch.setattr(download, "MODELS_DIR", tmp_path / "models")
    selected: list[str] = []
    monkeypatch.setattr(
        download, "download_one", lambda artifact, **kwargs: selected.append(artifact.group)
    )

    download.download_all(only="kokoro")

    assert set(selected) == {"kokoro"}


def test_download_command_passes_the_config_groups(monkeypatch):
    cfg = Config()
    cfg.tts.backend = "kokoro"
    monkeypatch.setattr(cli, "_cfg", lambda args: cfg)
    captured: dict = {}
    monkeypatch.setattr(download, "download_all", lambda **kwargs: captured.update(kwargs))

    args = SimpleNamespace(only=None, force=False, verify=False, tier=None)
    assert cli.cmd_download(args) == 0
    assert captured["groups"] == {"stt", "vad", "llm", "kokoro"}


def test_download_command_only_skips_the_config(monkeypatch):
    def _no_config(args):
        raise AssertionError("--only must not load the config")

    monkeypatch.setattr(cli, "_cfg", _no_config)
    captured: dict = {}
    monkeypatch.setattr(download, "download_all", lambda **kwargs: captured.update(kwargs))

    args = SimpleNamespace(only="llm", force=False, verify=True, tier="entry_cpu")
    assert cli.cmd_download(args) == 0
    assert captured == {
        "only": "llm",
        "force": False,
        "verify": True,
        "tier": "entry_cpu",
        "groups": None,
    }
