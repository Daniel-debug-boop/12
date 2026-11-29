"""Portable language/accent packs.

A pack is a zip with a `pack.json` at the root::

    {
      "id": "ur-en",
      "name": "Urdu -> English",
      "version": "1.0.0",
      "glossary": [{"canonical": "Kubernetes", "variants": ["کوبرنیٹس"]}],
      "protected_patterns": ["\\b\\d{3,}\\b"],
      "stt": {"language": "ur"},
      "llm": {"target_language": "English"},
      "tts": {"voice": "af_heart", "lang": "en-us"},
      "runtime": {"mode": "translate"}
    }

`aivoice packs use ur-en` stores the selection in `packs/active.json`; every
later `load_config()` applies it. Packs never execute code: they only change
allow-listed config keys and add a glossary file.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import tempfile
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

from .errors import ConfigError

log = logging.getLogger(__name__)

PACK_FILE = "pack.json"
ACTIVE_FILE = "active.json"
_SLUG = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")

# Only these dotted keys may be changed by a pack. Anything else is rejected so
# a downloaded pack cannot silently point the pipeline at arbitrary files.
_ALLOWED = {
    "stt.language",
    "llm.target_language",
    "tts.voice",
    "tts.lang",
    "tts.speed",
    "tts.backend",
    "runtime.mode",
    "vad.min_silence_ms",
    "vad.threshold",
    "inbound.target_language",
}


@dataclass(frozen=True)
class Pack:
    id: str
    name: str
    version: str
    root: Path
    meta: dict

    @property
    def glossary_path(self) -> Path | None:
        p = self.root / "glossary.json"
        return p if p.exists() else None


def _root(root: str | Path) -> Path:
    return Path(root).expanduser().resolve()


def _safe_extract(zf: zipfile.ZipFile, dest: Path) -> None:
    dest = dest.resolve()
    for member in zf.infolist():
        target = (dest / member.filename).resolve()
        if not str(target).startswith(str(dest) + "/") and target != dest:
            raise ConfigError(f"unsafe path in pack: {member.filename!r}")
    zf.extractall(dest)


def _read_meta(zf: zipfile.ZipFile) -> dict:
    try:
        raw = zf.read(PACK_FILE)
    except KeyError as exc:
        raise ConfigError("pack has no pack.json") from exc
    try:
        meta = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ConfigError(f"invalid pack.json: {exc}") from exc
    if not isinstance(meta, dict):
        raise ConfigError("pack.json must be an object")
    pid = str(meta.get("id", "")).strip()
    if not _SLUG.match(pid):
        raise ConfigError(f"pack id {pid!r} must match {_SLUG.pattern}")
    meta.setdefault("name", pid)
    meta.setdefault("version", "1.0.0")
    return meta


def _write_glossary(dest: Path, meta: dict) -> None:
    terms = meta.get("glossary") or []
    patterns = meta.get("protected_patterns") or []
    if not terms and not patterns:
        return
    payload = {"terms": terms, "protected_patterns": patterns}
    (dest / "glossary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def install(
    source: str | Path,
    root: str | Path,
    *,
    force: bool = False,
    sha256: str | None = None,
) -> Pack:
    """Install a pack from a local .zip or an https:// URL.

    Remote packs must use HTTPS. Pass ``sha256`` to pin the archive digest; a
    mismatch aborts before anything is extracted.
    """
    base = _root(root)
    base.mkdir(parents=True, exist_ok=True)
    source_s = str(source)
    tmp_zip: Path | None = None
    try:
        if source_s.startswith("http://"):
            raise ConfigError(
                "refusing to install a pack over plain HTTP",
                hint="use an https:// URL or a local .zip file",
            )
        if source_s.startswith("https://"):
            fd, name = tempfile.mkstemp(suffix=".zip", dir=base)
            os.close(fd)
            tmp_zip = Path(name)
            req = urllib.request.Request(source_s, headers={"User-Agent": "aivoice/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp, tmp_zip.open("wb") as fh:
                shutil.copyfileobj(resp, fh)
            zip_path = tmp_zip
        else:
            zip_path = Path(source_s).expanduser()
            if not zip_path.exists():
                raise ConfigError(f"pack not found: {zip_path}")
        if sha256 is not None:
            expected = sha256.strip().lower()
            got = _sha256_file(zip_path)
            if got != expected:
                raise ConfigError(
                    f"pack checksum mismatch: expected {expected[:16]}..., got {got[:16]}...",
                    hint="re-download the pack or update the --sha256 you were given",
                )
        with zipfile.ZipFile(zip_path) as zf:
            meta = _read_meta(zf)
            pid = str(meta["id"])
            dest = base / pid
            if dest.exists() and not force:
                raise ConfigError(
                    f"pack {pid!r} is already installed",
                    hint="use `aivoice packs remove <id>` or pass --force",
                )
            staging = base / f".install-{pid}"
            shutil.rmtree(staging, ignore_errors=True)
            staging.mkdir(parents=True)
            _safe_extract(zf, staging)
            _write_glossary(staging, meta)
            if dest.exists():
                shutil.rmtree(dest)
            staging.rename(dest)
        return Pack(pid, str(meta["name"]), str(meta["version"]), dest, meta)
    finally:
        if tmp_zip is not None:
            tmp_zip.unlink(missing_ok=True)


def load(root: str | Path, pack_id: str) -> Pack:
    dest = _root(root) / pack_id
    meta_path = dest / PACK_FILE
    if not meta_path.exists():
        raise ConfigError(f"pack {pack_id!r} is not installed")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    return Pack(pack_id, str(meta.get("name", pack_id)), str(meta.get("version", "?")), dest, meta)


def list_packs(root: str | Path) -> list[Pack]:
    base = _root(root)
    if not base.exists():
        return []
    out: list[Pack] = []
    for child in sorted(base.iterdir()):
        if child.is_dir() and (child / PACK_FILE).exists():
            try:
                out.append(load(base, child.name))
            except (ConfigError, json.JSONDecodeError):
                log.warning("ignoring broken pack at %s", child)
    return out


def remove(root: str | Path, pack_id: str) -> None:
    dest = _root(root) / pack_id
    if not dest.exists():
        raise ConfigError(f"pack {pack_id!r} is not installed")
    shutil.rmtree(dest)
    if active_id(root) == pack_id:
        deactivate(root)


def activate(root: str | Path, pack_id: str) -> None:
    pack = load(root, pack_id)  # validates it exists
    base = _root(root)
    (base / ACTIVE_FILE).write_text(json.dumps({"id": pack.id}, indent=2), encoding="utf-8")
    log.info("active pack -> %s (%s)", pack.name, pack.id)


def deactivate(root: str | Path) -> None:
    (_root(root) / ACTIVE_FILE).unlink(missing_ok=True)


def active_id(root: str | Path) -> str | None:
    p = _root(root) / ACTIVE_FILE
    if not p.exists():
        return None
    try:
        return str(json.loads(p.read_text(encoding="utf-8")).get("id") or "") or None
    except (OSError, json.JSONDecodeError):
        return None


def _set_dotted(obj, key: str, value) -> None:
    parts = key.split(".")
    cursor = obj
    for part in parts[:-1]:
        cursor = getattr(cursor, part)
    current = getattr(cursor, parts[-1])
    # Coerce to the existing field's type so YAML-ish pack values stay safe.
    if isinstance(current, bool):
        value = bool(value)
    elif isinstance(current, int) and not isinstance(current, bool):
        value = int(value)
    elif isinstance(current, float):
        value = float(value)
    elif isinstance(current, str):
        value = str(value)
    setattr(cursor, parts[-1], value)


def apply_pack(cfg, pack: Pack) -> list[str]:
    """Mutate `cfg` with the pack's allow-listed settings. Returns changed keys."""
    changed: list[str] = []
    for section in ("stt", "llm", "tts", "runtime", "vad", "inbound"):
        values = pack.meta.get(section) or {}
        if not isinstance(values, dict):
            raise ConfigError(f"pack {pack.id}: {section} must be an object")
        for key, value in values.items():
            dotted = f"{section}.{key}"
            if dotted not in _ALLOWED:
                raise ConfigError(
                    f"pack {pack.id}: {dotted!r} is not an allowed setting",
                    hint=f"allowed: {', '.join(sorted(_ALLOWED))}",
                )
            _set_dotted(cfg, dotted, value)
            changed.append(dotted)
    if pack.glossary_path is not None:
        cfg.llm.glossary_path = str(pack.glossary_path)
        changed.append("llm.glossary_path")
    return changed


def apply_active_pack(cfg) -> str | None:
    """Apply the selected pack, if any. Safe to call on every config load."""
    try:
        root = cfg.resolve(cfg.packs.dir)
    except (AttributeError, TypeError):
        return None
    pid = active_id(root)
    if not pid:
        return None
    try:
        pack = load(root, pid)
        changed = apply_pack(cfg, pack)
    except ConfigError as exc:
        log.warning("active pack %r could not be applied: %s", pid, exc)
        return None
    log.info("pack %s applied (%s)", pid, ", ".join(changed) or "no overrides")
    return pid


__all__ = [
    "ACTIVE_FILE",
    "PACK_FILE",
    "Pack",
    "activate",
    "active_id",
    "apply_active_pack",
    "apply_pack",
    "deactivate",
    "install",
    "list_packs",
    "load",
    "remove",
]
