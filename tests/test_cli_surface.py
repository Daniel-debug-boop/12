from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pytest

from aivoice import cli


def test_version_exits_cleanly(capsys) -> None:
    with pytest.raises(SystemExit) as exc:
        cli.main(["--version"])
    assert exc.value.code == 0
    assert "aivoice" in capsys.readouterr().out


def test_config_prints_effective_yaml(capsys) -> None:
    assert cli.main(["config"]) == 0
    out = capsys.readouterr().out
    assert "audio:" in out and "tts:" in out


def test_glossary_lists_terms(capsys) -> None:
    assert cli.main(["glossary"]) == 0
    assert "glossary:" in capsys.readouterr().out


def test_glossary_repairs_text(capsys) -> None:
    assert cli.main(["glossary", "--text", "i has went to kubernetes yesterday"]) == 0
    out = capsys.readouterr().out
    assert "corrected:" in out and "masked:" in out


def test_doctor_json_is_machine_readable(capsys) -> None:
    code = cli.main(["doctor", "--json"])
    assert code in (0, 1)
    rows = json.loads(capsys.readouterr().out)
    assert isinstance(rows, list) and rows
    assert {"status", "check", "detail"} <= set(rows[0])


def test_devices_command_runs(capsys) -> None:
    assert cli.main(["devices"]) == 0


def test_profile_json(capsys) -> None:
    assert cli.main(["profile", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["profile"]
    assert data["available"]


def test_packs_full_lifecycle_through_cli(tmp_path: Path, capsys) -> None:
    zip_path = tmp_path / "pack.zip"
    meta = {
        "id": "ur-en",
        "name": "Urdu -> English",
        "version": "1.0.0",
        "llm": {"target_language": "English"},
    }
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("pack.json", json.dumps(meta))

    root = tmp_path / "packs"
    base = ["packs", "--set", f"packs.dir={root}"]

    assert cli.main([*base, "install", str(zip_path)]) == 0
    assert "installed ur-en" in capsys.readouterr().out

    assert cli.main([*base, "list"]) == 0
    assert "ur-en" in capsys.readouterr().out

    assert cli.main([*base, "show", "ur-en"]) == 0
    assert "ur-en" in capsys.readouterr().out

    assert cli.main([*base, "use", "ur-en"]) == 0
    assert "active pack" in capsys.readouterr().out

    assert cli.main([*base, "off"]) == 0
    assert cli.main([*base, "remove", "ur-en"]) == 0


def test_packs_requires_a_value(tmp_path: Path, capsys) -> None:
    base = ["packs", "--set", f"packs.dir={tmp_path / 'p'}"]
    for action in ("install", "use", "remove", "show"):
        assert cli.main([*base, action]) == 2
    capsys.readouterr()


def test_packs_list_on_empty_root(tmp_path: Path, capsys) -> None:
    assert cli.main(["packs", "--set", f"packs.dir={tmp_path / 'none'}", "list"]) == 0
    assert "no packs" in capsys.readouterr().out


def test_support_writes_a_bundle(tmp_path: Path, capsys) -> None:
    dest = tmp_path / "bundle.zip"
    assert cli.main(["support", "-o", str(dest)]) == 0
    assert dest.exists()
    assert "wrote" in capsys.readouterr().out


def test_unknown_key_override_is_reported(capsys) -> None:
    assert cli.main(["config", "--set", "nope.nope=1"]) == 1
    assert "error:" in capsys.readouterr().err
