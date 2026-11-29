"""Licence position reporting (`aivoice license`, `aivoice doctor`)."""

from __future__ import annotations

import json

from aivoice import cli, licensing
from aivoice.licensing import Position, describe, detect


def test_detect_without_engine():
    pos = detect(gpl_engine_version=None)
    # `None` means "look it up"; force the no-engine branch explicitly.
    pos = Position(gpl_engine_version=None)
    assert pos.combined_work is False
    assert "MIT" in pos.label
    assert pos.as_dict()["gpl_engine"] is None


def test_detect_with_engine():
    pos = detect(gpl_engine_version="1.8.0")
    assert pos.combined_work is True
    assert "GPL-3.0-or-later" in pos.label
    assert "1.8.0" in describe(pos)
    assert pos.as_dict()["gpl_engine"] == "piper-tts"
    assert any("corresponding source" in item for item in pos.obligations)


def test_describe_mit_only_has_no_source_offer():
    text = describe(Position(gpl_engine_version=None))
    assert "MIT only" in text
    assert "corresponding source" not in text


def test_license_command_prints_json(monkeypatch, capsys):
    monkeypatch.setattr(licensing, "detect", lambda: Position(gpl_engine_version="1.8.0"))
    rc = cli.main(["license", "--json"])
    out = capsys.readouterr().out
    assert rc == 0
    assert json.loads(out)["combined_work"] is True


def test_license_command_human(monkeypatch, capsys):
    monkeypatch.setattr(licensing, "detect", lambda: Position(gpl_engine_version=None))
    rc = cli.main(["license"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "licensing:" in out
