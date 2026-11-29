"""Reference-clip consent ledger for the voice-cloning path.

Configuration alone must never be enough to clone a voice. Every reference
recording is identified by its SHA-256 and has to have a recorded, revocable
acknowledgment in this ledger before the cloning backend may run. The ledger is
a separate file (``$AIVOICE_ROOT/consent/records.json``), so editing a YAML
config cannot conjure consent.

What a record captures, and why:

* ``reference_sha256`` - ties consent to the exact audio, not to a path name
  that could be repointed at someone else's recording.
* ``backend`` - ties consent to the model/pack identity that will use it, so a
  new cloning engine needs a new acknowledgment.
* ``ack_text_version`` - the acknowledgment wording can change; old records stay
  attributable to the text the person actually agreed to.
* ``acknowledged_at`` - UTC timestamp, required for any later audit.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import secrets
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, TextIO

from .config import PROJECT_ROOT, TtsConfig
from .errors import AIVoiceError

log = logging.getLogger(__name__)

CONSENT_VERSION = 2
ACK_TEXT_VERSION = "1.0"

ACK_TEXT = (
    "I confirm that (1) I have permission from the person whose voice is in this "
    "reference recording to use it to generate synthetic speech, (2) I will "
    "disclose that the speech is synthetic wherever a listener could be misled "
    "about who is speaking, and (3) I will stop using it if that permission is "
    "withdrawn."
)

DISCLOSURE = (
    "Disclosure: this voice is synthesized by AIVoice from a consented reference "
    "recording. It is not the live voice of a human speaker."
)


class ConsentRequiredError(AIVoiceError):
    """A cloning/reference-clip path was used without a recorded acknowledgment."""


@dataclass(frozen=True)
class ConsentRecord:
    id: str
    reference: str
    reference_sha256: str
    backend: str
    ack_text_version: str
    acknowledged_at: str
    note: str = ""
    version: int = field(default=CONSENT_VERSION)
    # Append-only ledger: a revocation is its own entry pointing at the grant it
    # cancels, so the history stays intact instead of a record disappearing.
    action: str = "grant"  # grant | revoke
    target: str = ""  # grant id this entry revokes
    prev_hash: str = ""
    entry_hash: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ConsentRecord:
        return cls(
            id=str(data.get("id") or ""),
            reference=str(data.get("reference") or ""),
            reference_sha256=str(data.get("reference_sha256") or ""),
            backend=str(data.get("backend") or ""),
            ack_text_version=str(data.get("ack_text_version") or ""),
            acknowledged_at=str(data.get("acknowledged_at") or ""),
            note=str(data.get("note") or ""),
            version=int(data.get("version") or CONSENT_VERSION),
            action=str(data.get("action") or "grant"),
            target=str(data.get("target") or ""),
            prev_hash=str(data.get("prev_hash") or ""),
            entry_hash=str(data.get("entry_hash") or ""),
        )


# Fields covered by the chain hash, in a fixed order (see `entry_digest`).
_HASH_FIELDS = (
    "id",
    "reference",
    "reference_sha256",
    "backend",
    "ack_text_version",
    "acknowledged_at",
    "note",
    "version",
    "action",
    "target",
)


def entry_digest(record: ConsentRecord, prev_hash: str) -> str:
    """SHA-256 over this entry's fields plus the previous entry's hash."""
    payload = {name: getattr(record, name) for name in _HASH_FIELDS}
    body = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(f"{prev_hash}\n{body}".encode()).hexdigest()


def verify_chain(entries: list[ConsentRecord]) -> tuple[bool, str]:
    """Recompute the hash chain; returns (ok, human-readable detail)."""
    prev = ""
    for index, entry in enumerate(entries):
        expected = entry_digest(replace(entry, prev_hash=prev, entry_hash=""), prev)
        if not entry.entry_hash:
            return False, f"entry {index} ({entry.id or entry.action}) is not chained"
        if entry.prev_hash != prev or entry.entry_hash != expected:
            return False, (
                f"entry {index} ({entry.id or entry.action}) does not match the chain; "
                "the ledger was edited outside AIVoice"
            )
        prev = entry.entry_hash
    head = prev[:16] or "empty"
    return True, f"{len(entries)} entr{'y' if len(entries) == 1 else 'ies'} chained, head {head}"


# --------------------------------------------------------------------------- #
# Ledger storage
# --------------------------------------------------------------------------- #
def consent_dir(root: str | Path | None = None) -> Path:
    return Path(root).expanduser() / "consent" if root else PROJECT_ROOT / "consent"


def ledger_path(root: str | Path | None = None) -> Path:
    return consent_dir(root) / "records.json"


def load_entries(root: str | Path | None = None) -> list[ConsentRecord]:
    """Every entry, oldest first, including revocations (the audit history)."""
    path = ledger_path(root)
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        # Fail closed: an unreadable ledger is not "no records exist", it is a
        # state we refuse to guess about.
        raise ConsentRequiredError(
            f"consent ledger is unreadable: {exc}",
            hint=f"restore or delete {path} and re-grant consent",
        ) from exc
    raw = data.get("records") if isinstance(data, dict) else None
    if not isinstance(raw, list):
        raise ConsentRequiredError(
            f"consent ledger has an unexpected shape: {path}",
            hint=f"delete {path} and re-grant consent",
        )
    entries = [ConsentRecord.from_dict(item) for item in raw if isinstance(item, dict)]
    # A ledger written before chaining existed (version 1) has no hashes yet; it
    # is accepted and re-chained on the next write instead of locking the user out.
    if int(data.get("version") or 1) >= 2:
        ok, detail = verify_chain(entries)
        if not ok:
            raise ConsentRequiredError(
                f"consent ledger failed its integrity check: {detail}",
                hint=(
                    f"restore {path} from a backup; if none exists, delete it and "
                    "re-grant consent for the reference clips you still have permission for"
                ),
            )
    return entries


def active_records(entries: list[ConsentRecord]) -> list[ConsentRecord]:
    """Grants that have not been revoked by a later entry."""
    revoked = {entry.target for entry in entries if entry.action == "revoke"}
    return [entry for entry in entries if entry.action == "grant" and entry.id not in revoked]


def load_records(root: str | Path | None = None) -> list[ConsentRecord]:
    """Active grants only; use :func:`load_entries` for the full history."""
    return active_records(load_entries(root))


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".consent-", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _save(records: list[ConsentRecord], root: str | Path | None = None) -> list[ConsentRecord]:
    """Chain and write the ledger; returns the entries with their hashes."""
    chained: list[ConsentRecord] = []
    prev = ""
    for record in records:
        stamped = replace(record, prev_hash=prev, entry_hash="")
        stamped = replace(stamped, entry_hash=entry_digest(stamped, prev))
        chained.append(stamped)
        prev = stamped.entry_hash
    payload = {
        "version": CONSENT_VERSION,
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "head_hash": prev,
        "records": [r.to_dict() for r in chained],
    }
    _atomic_write(ledger_path(root), json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return chained


def reference_digest(path: str | Path) -> str:
    """SHA-256 of the reference recording; consent is bound to these bytes."""
    p = Path(path).expanduser()
    if not p.exists() or not p.is_file():
        raise ConsentRequiredError(
            f"reference clip not found: {p}",
            hint="point tts.voice_ref (or --reference) at a WAV file you have permission to use",
        )
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# --------------------------------------------------------------------------- #
# Grant / revoke / query
# --------------------------------------------------------------------------- #
def grant(
    reference: str | Path,
    *,
    backend: str,
    note: str = "",
    ack_text_version: str = ACK_TEXT_VERSION,
    root: str | Path | None = None,
) -> ConsentRecord:
    """Record an explicit acknowledgment for this exact reference recording."""
    resolved = Path(reference).expanduser().resolve()
    digest = reference_digest(resolved)
    # Re-granting replaces the earlier grant for the same audio+backend by
    # appending a revocation first, so the history stays append-only.
    entries = load_entries(root)
    for existing in active_records(entries):
        if existing.reference_sha256 == digest and existing.backend == (backend.strip() or "unknown"):
            entries.append(
                ConsentRecord(
                    id=f"revoke-{existing.id}",
                    reference=existing.reference,
                    reference_sha256=digest,
                    backend=existing.backend,
                    ack_text_version=existing.ack_text_version,
                    acknowledged_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    note="superseded by a re-grant",
                    action="revoke",
                    target=existing.id,
                )
            )
    # The id must be unique per entry: re-granting the same reference produces
    # a second grant with the same digest, and revoking one must not silently
    # cancel the other. The audio binding lives in reference_sha256, not in id.
    record = ConsentRecord(
        id=f"{digest[:12]}-{secrets.token_hex(4)}",
        reference=str(resolved),
        reference_sha256=digest,
        backend=backend.strip() or "unknown",
        ack_text_version=ack_text_version or ACK_TEXT_VERSION,
        acknowledged_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        note=note,
    )
    entries.append(record)
    saved = _save(entries, root)
    log.info("recorded consent %s for %s (%s)", record.id, resolved.name, record.backend)
    return saved[-1]


def revoke(identifier: str, root: str | Path | None = None) -> int:
    """Remove records matching an id, a digest or an exact reference path."""
    target = identifier.strip()
    entries = load_entries(root)
    needle = str(Path(target).expanduser().resolve()) if os.path.sep in target else target
    revoked = 0
    for record in active_records(entries):
        if needle in (record.id, record.reference_sha256, record.reference) or (
            record.reference_sha256.startswith(needle) and len(needle) >= 8
        ):
            entries.append(
                ConsentRecord(
                    id=f"revoke-{record.id}",
                    reference=record.reference,
                    reference_sha256=record.reference_sha256,
                    backend=record.backend,
                    ack_text_version=record.ack_text_version,
                    acknowledged_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    note=f"revoked via `aivoice consent revoke {target}`",
                    action="revoke",
                    target=record.id,
                )
            )
            revoked += 1
    if revoked:
        _save(entries, root)
        log.info("revoked %d consent record(s) matching %r", revoked, target)
    return revoked


def is_consented(
    reference: str | Path,
    backend: str | None = None,
    *,
    root: str | Path | None = None,
) -> bool:
    try:
        digest = reference_digest(reference)
    except ConsentRequiredError:
        return False
    for record in load_records(root):
        if record.reference_sha256 != digest:
            continue
        if backend and record.backend and record.backend != backend:
            continue
        return True
    return False


# --------------------------------------------------------------------------- #
# Enforcement
# --------------------------------------------------------------------------- #
def cloning_backend(cfg: TtsConfig) -> str | None:
    """Return a stable label for the configured cloning backend, if any."""
    kind = command = None
    if cfg.expressive_worker_command:
        kind, command = "expressive-worker", cfg.expressive_worker_command
    elif cfg.expressive_command:
        kind, command = "expressive-command", cfg.expressive_command
    elif cfg.command and any("{ref}" in str(part) for part in cfg.command):
        kind, command = "command", cfg.command
    if kind is None:
        return None
    program = Path(str(command[0])).name if command else "unknown"
    return f"{kind}:{program}"


def reference_path(cfg: TtsConfig) -> Path:
    ref = Path(cfg.voice_ref)
    return ref if ref.is_absolute() else PROJECT_ROOT / ref


def require_consent(cfg: TtsConfig, *, root: str | Path | None = None) -> str:
    """Raise unless the configured cloning path has recorded consent.

    Returns the disclosure text that the caller must emit when cloning is used,
    or an empty string when no cloning backend is configured.
    """
    label = cloning_backend(cfg)
    if label is None:
        return ""
    ref = reference_path(cfg)
    if not is_consented(ref, label, root=root):
        raise ConsentRequiredError(
            f"voice cloning is configured ({label}) but no consent is recorded for {ref}",
            hint=(
                f"obtain the speaker's consent, then run "
                f"`aivoice consent grant --reference {ref} --backend {label} --yes`; "
                "or remove tts.voice_ref / the cloning command"
            ),
        )
    return DISCLOSURE


def emit_disclosure(stream: TextIO | None = None) -> None:
    """Emit the synthetic-speech disclosure required by the EULA."""
    (stream or sys.stderr).write(DISCLOSURE + "\n")


__all__ = [
    "ACK_TEXT",
    "ACK_TEXT_VERSION",
    "CONSENT_VERSION",
    "DISCLOSURE",
    "ConsentRecord",
    "ConsentRequiredError",
    "active_records",
    "cloning_backend",
    "consent_dir",
    "emit_disclosure",
    "entry_digest",
    "grant",
    "is_consented",
    "ledger_path",
    "load_entries",
    "load_records",
    "reference_digest",
    "reference_path",
    "require_consent",
    "revoke",
    "verify_chain",
]
