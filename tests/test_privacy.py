"""Privacy inventory and purge: the retention story must be executable."""

from __future__ import annotations

import json
from pathlib import Path

from aivoice import cli
from aivoice.privacy import inventory, purge, report


def _root(tmp_path: Path) -> Path:
    for rel, text in {
        "logs/metrics.jsonl": "{}\n",
        "out/once.wav": "RIFF",
        "consent/records.json": "{}",
        "config/default.yaml": "tts: {}\n",
        "models/whisper.bin": "weights",
    }.items():
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return tmp_path


def test_inventory_marks_what_is_removable(tmp_path: Path):
    entries = {e.name: e for e in inventory(_root(tmp_path))}
    assert entries["logs"].removable and entries["out"].removable
    assert entries["consent"].removable is False
    assert entries["models"].removable is False
    assert entries["logs"].files == 1
    assert entries["logs"].human_size().endswith(("B", "KB", "MB", "GB"))


def test_report_names_each_directory(tmp_path: Path):
    text = report(_root(tmp_path))
    assert "logs" in text and "removable" in text and "kept" in text


def test_dry_run_deletes_nothing(tmp_path: Path):
    root = _root(tmp_path)
    removed = purge(root, dry_run=True)
    assert {e.name for e in removed} == {"logs", "out"}
    assert (root / "logs" / "metrics.jsonl").exists()


def test_purge_keeps_config_models_and_consent(tmp_path: Path):
    root = _root(tmp_path)
    purge(root)
    assert not (root / "logs").exists()
    assert not (root / "out").exists()
    assert (root / "config" / "default.yaml").exists()
    assert (root / "models" / "whisper.bin").exists()
    assert (root / "consent" / "records.json").exists()


def test_consent_ledger_requires_the_explicit_flag(tmp_path: Path):
    root = _root(tmp_path)
    purge(root, include_consent=True)
    assert not (root / "consent").exists()


def test_cli_json_inventory(tmp_path: Path, capsys):
    assert cli.main(["privacy", "--root", str(_root(tmp_path)), "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert any(row["name"] == "logs" for row in rows)


def test_cli_purge_dry_run(tmp_path: Path, capsys):
    root = _root(tmp_path)
    assert cli.main(["privacy", "--root", str(root), "--purge", "--dry-run"]) == 0
    assert "would delete logs/" in capsys.readouterr().out
    assert (root / "logs").exists()


def test_cli_purge_actually_deletes(tmp_path: Path, capsys):
    root = _root(tmp_path)
    assert cli.main(["privacy", "--root", str(root), "--purge"]) == 0
    assert "deleted logs/" in capsys.readouterr().out
    assert not (root / "logs").exists()
