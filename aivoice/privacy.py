"""What AIVoice leaves on disk, and how to remove it.

`legal/PRIVACY.md` promises a local-only pipeline and a documented retention
story, but there was no way for an operator to *see* what the product wrote or
to delete it: logs, saved WAVs, transcripts and the consent ledger all lived in
different directories. This module turns that into an inventory plus a purge.

Nothing here touches the models or the user's config: re-downloading weights is
expensive and losing a tuned config is destructive. Those are reported, never
deleted.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .config import PROJECT_ROOT

# Directory name -> what a user would lose if it disappeared.
PURGEABLE: dict[str, str] = {
    "logs": "timing logs, metrics and bench output",
    "out": "processed audio and saved transcripts",
    "recordings": "recorded input audio",
}
CONSENT_DIR = "consent"
KEPT: dict[str, str] = {
    "config": "your configuration and glossary (kept)",
    "models": "downloaded model weights (kept; re-download instead)",
    "voices": "voice references and embeddings (kept; delete deliberately)",
}


@dataclass(frozen=True)
class Entry:
    name: str
    path: Path
    description: str
    files: int
    bytes: int
    removable: bool

    def human_size(self) -> str:
        size = float(self.bytes)
        for unit in ("B", "KB", "MB", "GB"):
            if size < 1024 or unit == "GB":
                return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
            size /= 1024
        return f"{size:.1f} GB"


def _measure(path: Path) -> tuple[int, int]:
    if not path.exists():
        return 0, 0
    if path.is_file():
        return 1, path.stat().st_size
    files = size = 0
    for child in path.rglob("*"):
        if child.is_file():
            files += 1
            try:
                size += child.stat().st_size
            except OSError:  # pragma: no cover - raced deletion
                pass
    return files, size


def inventory(root: str | Path | None = None) -> list[Entry]:
    """Every directory the product writes, with its size and removability."""
    base = Path(root).expanduser() if root else PROJECT_ROOT
    entries: list[Entry] = []
    for name, description in {**PURGEABLE, CONSENT_DIR: "voice-cloning consent records"}.items():
        path = base / name
        if path.exists():
            files, size = _measure(path)
            entries.append(Entry(name, path, description, files, size, name in PURGEABLE))
    for name, description in KEPT.items():
        path = base / name
        if path.exists():
            files, size = _measure(path)
            entries.append(Entry(name, path, description, files, size, False))
    return entries


def purge(
    root: str | Path | None = None,
    *,
    include_consent: bool = False,
    dry_run: bool = False,
) -> list[Entry]:
    """Delete the removable entries; returns what was (or would be) removed."""
    removed: list[Entry] = []
    for entry in inventory(root):
        removable = entry.removable or (include_consent and entry.name == CONSENT_DIR)
        if not removable:
            continue
        removed.append(entry)
        if dry_run:
            continue
        for child in sorted(entry.path.rglob("*"), reverse=True):
            try:
                if child.is_dir():
                    child.rmdir()
                else:
                    child.unlink()
            except OSError:  # pragma: no cover - permissions
                pass
        try:
            entry.path.rmdir()
        except OSError:
            pass
    return removed


def report(root: str | Path | None = None) -> str:
    entries = inventory(root)
    if not entries:
        return "nothing stored: no logs, saved audio, consent records or models found"
    width = max(len(e.name) for e in entries)
    lines = [f"{'directory':<{width}}  {'files':>6}  {'size':>10}  contents"]
    for e in entries:
        mark = "removable" if e.removable else "kept"
        lines.append(
            f"{e.name:<{width}}  {e.files:>6}  {e.human_size():>10}  {e.description} [{mark}]"
        )
    return "\n".join(lines)


__all__ = ["CONSENT_DIR", "KEPT", "PURGEABLE", "Entry", "inventory", "purge", "report"]
