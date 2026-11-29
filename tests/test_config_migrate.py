"""Config schema version and `aivoice upgrade`."""

from __future__ import annotations

from pathlib import Path

import pytest

from aivoice import cli
from aivoice.config import CONFIG_SCHEMA_VERSION, load_config
from aivoice.config_migrate import migrate_file, schema_version_of
from aivoice.errors import ConfigError

LEGACY = """# hand-written config: comments must survive
tts:
  voice: am_michael   # a tuned value
audio:
  block_ms: 32
"""


def test_defaults_carry_the_current_schema():
    cfg = load_config()
    assert cfg.schema_version == CONFIG_SCHEMA_VERSION


def test_unversioned_config_is_schema_1_and_still_loads(tmp_path: Path):
    p = tmp_path / "legacy.yaml"
    p.write_text(LEGACY, encoding="utf-8")
    assert schema_version_of({"tts": {}}) == 1
    cfg = load_config(p)
    assert cfg.tts.voice == "am_michael"


def test_migration_stamps_the_version_and_keeps_comments(tmp_path: Path):
    p = tmp_path / "legacy.yaml"
    p.write_text(LEGACY, encoding="utf-8")

    result = migrate_file(p)

    assert result.changed and result.from_version == 1
    assert result.to_version == CONFIG_SCHEMA_VERSION
    text = p.read_text(encoding="utf-8")
    assert "schema_version: 2" in text
    assert "# hand-written config: comments must survive" in text
    assert "am_michael   # a tuned value" in text
    assert result.backup and result.backup.read_text(encoding="utf-8") == LEGACY
    assert load_config(p).tts.voice == "am_michael"


def test_migration_is_idempotent(tmp_path: Path):
    p = tmp_path / "c.yaml"
    p.write_text(LEGACY, encoding="utf-8")
    migrate_file(p)
    second = migrate_file(p)
    assert second.changed is False
    assert p.read_text(encoding="utf-8").count("schema_version:") == 1


def test_dry_run_changes_nothing(tmp_path: Path):
    p = tmp_path / "c.yaml"
    p.write_text(LEGACY, encoding="utf-8")
    result = migrate_file(p, dry_run=True)
    assert result.changed
    assert p.read_text(encoding="utf-8") == LEGACY
    assert not p.with_suffix(".yaml.bak").exists()


def test_missing_file_is_not_an_error(tmp_path: Path):
    result = migrate_file(tmp_path / "nope.yaml")
    assert result.changed is False
    assert "no config file" in result.describe()


def test_a_future_schema_is_refused_not_rewritten(tmp_path: Path):
    p = tmp_path / "future.yaml"
    p.write_text("schema_version: 99\ntts:\n  voice: af_heart\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="newer AIVoice"):
        migrate_file(p)
    assert p.read_text(encoding="utf-8").startswith("schema_version: 99")


def test_a_future_schema_is_refused_when_loading(tmp_path: Path):
    p = tmp_path / "future.yaml"
    p.write_text("schema_version: 99\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="newer than this build"):
        load_config(p)


def test_upgrade_command(tmp_path: Path, capsys):
    p = tmp_path / "c.yaml"
    p.write_text(LEGACY, encoding="utf-8")
    assert cli.main(["upgrade", "--config", str(p)]) == 0
    out = capsys.readouterr().out
    assert "schema 1 -> 2" in out
    assert "scripts/install.sh" in out
