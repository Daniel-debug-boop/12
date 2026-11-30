from __future__ import annotations

import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from aivoice import cli

REPO = Path(__file__).resolve().parents[1]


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


def test_glossary_suggest_mines_transcripts(tmp_path, capsys) -> None:
    (tmp_path / "utt_0001.txt").write_text(
        '{"in": "we deploy to kuberneddies tonight", "out": "ignored"}',
        encoding="utf-8",
    )
    code = cli.main(
        ["glossary", "suggest", "--from", str(tmp_path), "--min-count", "1", "--json"]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload and payload[0]["canonical"] == "Kubernetes"
    assert payload[0]["kind"] == "variant"
    assert "kuberneddies" in payload[0]["variants"][0].lower()


def test_glossary_suggest_reports_unknown_names(tmp_path, capsys) -> None:
    (tmp_path / "call.log").write_text(
        "2026-01-02 INFO aivoice.pipeline: [1] en: we met Halcyon Freight on friday\n"
        "2026-01-02 INFO aivoice.pipeline: [2] en: i told Halcyon Freight about it\n",
        encoding="utf-8",
    )
    code = cli.main(
        ["glossary", "suggest", "--from", str(tmp_path), "--min-count", "1", "--json"]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert any(
        entry["kind"] == "new_term" and entry["canonical"] == "Halcyon Freight"
        for entry in payload
    )


def test_glossary_suggest_prints_a_scan_summary(tmp_path, capsys) -> None:
    (tmp_path / "utt_0001.txt").write_text(
        '{"in": "we deploy to kuberneddies tonight", "out": "ignored"}',
        encoding="utf-8",
    )
    assert cli.main(["glossary", "suggest", "--from", str(tmp_path), "--min-count", "1"]) == 0
    out = capsys.readouterr().out
    assert "scanned 1 file(s)" in out
    assert "windows scored" in out


def test_glossary_suggest_flags_bound_the_scan(tmp_path, capsys) -> None:
    for i in range(3):
        (tmp_path / f"{i}.log").write_text(
            f"2026-01-02 INFO aivoice.pipeline: [1] en: we deploy to kuberneddies {i}\n",
            encoding="utf-8",
        )
    code = cli.main(
        [
            "glossary",
            "suggest",
            "--from",
            str(tmp_path),
            "--min-count",
            "1",
            "--max-files",
            "1",
        ]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "scanned 1 file(s)" in out and "skipped 2" in out


def test_glossary_suggest_flags_widen_the_scan(tmp_path, capsys) -> None:
    for i in range(3):
        (tmp_path / f"{i}.log").write_text(
            f"2026-01-02 INFO aivoice.pipeline: [1] en: we deploy to kuberneddies {i}\n",
            encoding="utf-8",
        )
    assert (
        cli.main(
            [
                "glossary",
                "suggest",
                "--from",
                str(tmp_path),
                "--min-count",
                "1",
                "--max-files",
                "10",
            ]
        )
        == 0
    )
    assert "scanned 3 file(s)" in capsys.readouterr().out


def test_glossary_suggest_rejects_bad_bounds(tmp_path, capsys) -> None:
    (tmp_path / "a.log").write_text("[1] en: hi", encoding="utf-8")
    assert (
        cli.main(
            ["glossary", "suggest", "--from", str(tmp_path), "--max-files", "0"]
        )
        == 2
    )
    assert "--max-files" in capsys.readouterr().err
    assert (
        cli.main(["glossary", "suggest", "--from", str(tmp_path), "--max-mb", "0"])
        == 2
    )
    assert "--max-mb" in capsys.readouterr().err


def test_glossary_suggest_reports_missing_sources(tmp_path, capsys) -> None:
    code = cli.main(["glossary", "suggest", "--from", str(tmp_path / "nope")])
    assert code == 1
    assert "no transcripts found" in capsys.readouterr().err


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


def _run_with_root(root: Path, *args: str, debug: bool = False) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "AIVOICE_ROOT": str(root)}
    env.pop("AIVOICE_DEBUG", None)
    if debug:
        env["AIVOICE_DEBUG"] = "1"
    return subprocess.run(
        [sys.executable, "-m", "aivoice", *args],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def test_filesystem_error_is_a_clean_message_not_a_traceback(tmp_path: Path) -> None:
    blocker = tmp_path / "blocker"
    blocker.write_text("a file where a directory is expected")
    result = _run_with_root(blocker / "nested", "support")
    assert result.returncode == 1
    assert "Traceback" not in result.stderr, result.stderr
    assert "error:" in result.stderr
    assert "hint:" in result.stderr


def test_unexpected_errors_are_one_line_not_a_traceback(monkeypatch, capsys) -> None:
    def boom(args):
        raise RuntimeError("kaboom")

    monkeypatch.setattr(cli, "cmd_doctor", boom)
    monkeypatch.delenv("AIVOICE_DEBUG", raising=False)
    assert cli.main(["doctor"]) == 1
    err = capsys.readouterr().err
    assert "unexpected internal error" in err and "kaboom" in err
    assert "Traceback" not in err
    assert "AIVOICE_DEBUG=1" in err


def test_debug_env_reraises_unexpected_errors(monkeypatch) -> None:
    def boom(args):
        raise RuntimeError("kaboom")

    monkeypatch.setattr(cli, "cmd_doctor", boom)
    monkeypatch.setenv("AIVOICE_DEBUG", "1")
    with pytest.raises(RuntimeError, match="kaboom"):
        cli.main(["doctor"])


def test_debug_env_keeps_the_traceback_for_bug_reports(tmp_path: Path) -> None:
    blocker = tmp_path / "blocker"
    blocker.write_text("a file where a directory is expected")
    result = _run_with_root(blocker / "nested", "support", debug=True)
    assert result.returncode == 1
    assert "Traceback" in result.stderr
