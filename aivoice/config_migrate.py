"""Config schema versioning and in-place migration.

A YAML file written by an older AIVoice is the first thing a support ticket is
about after an upgrade ("I upgraded and my config broke"). Loading already
rejects unknown keys, so a *newer* file must say so clearly and an *older* file
must be upgradeable without losing the comments a user added.

The migration is textual on purpose: `schema_version` is a root key and the
rest of the file is left byte-for-byte alone, so `default.yaml` keeps its
comments and hand-tuned values. Every migration is verified by reloading the
result through the normal loader before anything is replaced, and the previous
file is kept as `*.bak`.
"""

from __future__ import annotations

import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .config import (
    CONFIG_SCHEMA_VERSION,
    DEFAULT_CONFIG_PATH,
    Config,
    _build,
    _read_yaml,
)
from .errors import ConfigError

_VERSION_LINE = re.compile(r"^schema_version:\s*(\d+)\s*$", re.MULTILINE)


@dataclass(frozen=True)
class MigrationResult:
    path: Path
    from_version: int
    to_version: int
    changed: bool
    backup: Path | None = None
    notes: tuple[str, ...] = field(default_factory=tuple)

    def describe(self) -> str:
        if not self.changed:
            if self.notes:
                return f"{self.path}: {'; '.join(self.notes)}"
            return f"{self.path}: already schema {self.to_version}, nothing to migrate"
        lines = [f"{self.path}: schema {self.from_version} -> {self.to_version}"]
        lines.extend(f"  - {note}" for note in self.notes)
        if self.backup:
            lines.append(f"  previous file kept at {self.backup}")
        return "\n".join(lines)


def schema_version_of(data: dict) -> int:
    """Version of an already-parsed config mapping (unversioned == 1)."""
    raw = data.get("schema_version", 1)
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ConfigError(
            f"schema_version must be an integer, got {raw!r}",
            hint="delete the line and run `aivoice upgrade`",
        )
    return raw


def _check_not_from_the_future(version: int, path: Path) -> None:
    if version > CONFIG_SCHEMA_VERSION:
        raise ConfigError(
            f"{path} was written by a newer AIVoice (schema {version} > {CONFIG_SCHEMA_VERSION})",
            hint="upgrade the package: bash scripts/install.sh, then `aivoice upgrade`",
        )


def _stamp(text: str, version: int) -> str:
    """Return the config text with its `schema_version` root key set."""
    if _VERSION_LINE.search(text):
        return _VERSION_LINE.sub(f"schema_version: {version}", text, count=1)
    header = ""
    body = text
    # Keep a leading comment block (the generated header) on top.
    lines = text.splitlines(keepends=True)
    while lines and (lines[0].startswith("#") or not lines[0].strip()):
        header += lines.pop(0)
    body = "".join(lines)
    return f"{header}schema_version: {version}\n{body}"


def _validated(text: str, path: Path) -> dict:
    try:
        data = yaml.safe_load(text) or {}
    except yaml.YAMLError as exc:
        raise ConfigError(f"migration produced invalid YAML for {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: top level must be a mapping")
    _build(Config, data)  # raises on unknown keys or bad types
    return data


def migrate_file(
    path: str | Path | None = None,
    *,
    dry_run: bool = False,
    to_version: int = CONFIG_SCHEMA_VERSION,
) -> MigrationResult:
    """Migrate one config file to the current schema, preserving comments."""
    target = Path(path).expanduser() if path else DEFAULT_CONFIG_PATH
    if not target.exists():
        return MigrationResult(target, CONFIG_SCHEMA_VERSION, CONFIG_SCHEMA_VERSION, False,
                               notes=("no config file at this path; `aivoice setup` writes one",))

    text = target.read_text(encoding="utf-8")
    try:
        data = yaml.safe_load(text) or {}
    except yaml.YAMLError as exc:
        raise ConfigError(f"invalid YAML in {target}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"{target}: top level must be a mapping")

    from_version = schema_version_of(data)
    _check_not_from_the_future(from_version, target)
    if from_version >= to_version:
        return MigrationResult(target, from_version, to_version, False)

    notes: list[str] = []
    new_text = _stamp(text, to_version)
    if to_version >= 2:
        notes.append("recorded the schema version so future upgrades can migrate deliberately")
    _validated(new_text, target)

    if dry_run:
        return MigrationResult(target, from_version, to_version, True, notes=tuple(notes))

    backup = target.with_suffix(target.suffix + ".bak")
    shutil.copy2(target, backup)
    target.write_text(new_text, encoding="utf-8")
    return MigrationResult(target, from_version, to_version, True, backup=backup,
                           notes=tuple(notes))


def upgrade_data(data: dict) -> dict:
    """In-memory equivalent of :func:`migrate_file` (used by tests and tools)."""
    version = schema_version_of(data)
    _check_not_from_the_future(version, Path("<config>"))
    out = dict(data)
    if version < CONFIG_SCHEMA_VERSION:
        out["schema_version"] = CONFIG_SCHEMA_VERSION
    return out


def current_version(path: str | Path | None = None) -> int:
    target = Path(path).expanduser() if path else DEFAULT_CONFIG_PATH
    return schema_version_of(_read_yaml(target))


__all__ = [
    "MigrationResult",
    "current_version",
    "migrate_file",
    "schema_version_of",
    "upgrade_data",
]
