"""Offline trial and license activation.

Binds a build to the machine's hardware UUID, grants a 3-day free trial on
first run, and verifies an offline license key (HMAC-signed payload) without
any network access.

This is a *soft* guard: it stops casual piracy of a prepacked installer, not
a determined attacker. Production should move to RSA public-key verification
and a hardware-locked binary; the interface here is designed so that swap is
localised to `_verify_signature`.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import os
import platform
import time
import uuid
from pathlib import Path

log = logging.getLogger(__name__)

TRIAL_DAYS = 3
TRIAL_SECONDS = TRIAL_DAYS * 86400

# Embedded signing secret. Replace with a real secret at build time (inject via
# environment / build step). Verification uses only this; the key never needs
# network access.
_SIGNING_SECRET = b"aivoice-offline-license-v1-change-me-at-build"


def _state_dir(root: str | os.PathLike | None = None) -> Path:
    if root is not None:
        base = Path(root)
    else:
        base = Path.home() / ".aivoice"
    base.mkdir(parents=True, exist_ok=True)
    return base


def hardware_id() -> str:
    """Best-effort stable machine identifier (no network)."""
    # Linux: /etc/machine-id
    for candidate in ("/etc/machine-id", "/var/lib/dbus/machine-id"):
        p = Path(candidate)
        if p.exists():
            try:
                val = p.read_text(encoding="utf-8").strip()
                if val:
                    return val
            except OSError:
                pass
    # macOS
    if platform.system() == "Darwin":
        try:
            import subprocess

            out = subprocess.check_output(
                ["ioreg", "-rd1", "-c", "IOPlatformExpertDevice"], text=True
            )
            for line in out.splitlines():
                if "IOPlatformUUID" in line:
                    return line.split("=")[-1].strip().strip('"')
        except (OSError, IndexError, subprocess.SubprocessError) as exc:
            log.debug("macOS hardware id probe failed: %s", exc)
    # Windows: registry
    if platform.system() == "Windows":
        try:
            import subprocess

            out = subprocess.check_output(
                ["reg", "query", "HKLM\\SOFTWARE\\Microsoft\\Cryptography", "/v", "MachineGuid"],
                text=True,
            )
            for line in out.splitlines():
                if "MachineGuid" in line:
                    return line.split()[-1].strip()
        except (OSError, IndexError, subprocess.SubprocessError) as exc:
            log.debug("windows hardware id probe failed: %s", exc)
    # Fallback: node (MAC-based) — not ideal but stable-ish
    node = str(uuid.getnode())
    if node and node not in ("", "000000000000000"):
        return node
    try:
        import socket

        return socket.gethostname()
    except OSError as exc:
        log.debug("hostname probe failed: %s", exc)
        return "unknown"


def _trial_path(root=None) -> Path:
    return _state_dir(root) / "trial.json"


def _license_path(root=None) -> Path:
    return _state_dir(root) / "license.json"


def _now() -> int:
    return int(time.time())


def trial_status(root=None) -> tuple[bool, int]:
    """Return (still_in_trial, seconds_remaining)."""
    path = _trial_path(root)
    if not path.exists():
        data = {"started_at": _now(), "hardware_id": hardware_id()}
        path.write_text(json.dumps(data), encoding="utf-8")
        return True, TRIAL_SECONDS
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        data = {"started_at": _now(), "hardware_id": hardware_id()}
        path.write_text(json.dumps(data), encoding="utf-8")
        return True, TRIAL_SECONDS
    if data.get("hardware_id") != hardware_id():
        # Moved to a different machine: reset trial
        data = {"started_at": _now(), "hardware_id": hardware_id()}
        path.write_text(json.dumps(data), encoding="utf-8")
        return True, TRIAL_SECONDS
    elapsed = _now() - int(data.get("started_at", _now()))
    remaining = TRIAL_SECONDS - elapsed
    return remaining > 0, max(0, remaining)


def _verify_signature(payload: dict, signature: str) -> bool:
    """Verify an HMAC-SHA256 signature over the canonical JSON payload."""
    msg = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    expected = hmac.new(_SIGNING_SECRET, msg, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, signature)


def activate(key: str, root=None) -> tuple[bool, str]:
    """Validate and store a license key. Returns (ok, message)."""
    try:
        raw = base64.urlsafe_b64decode(key.strip().encode("ascii") + b"==")
        obj = json.loads(raw.decode("utf-8"))
    except ValueError:
        return False, "malformed license key"
    payload = obj.get("payload")
    signature = obj.get("sig")
    if not isinstance(payload, dict) or not isinstance(signature, str):
        return False, "malformed license key"
    if not _verify_signature(payload, signature):
        return False, "invalid signature"
    if payload.get("hardware_id") != hardware_id():
        return False, "license is bound to a different machine"
    if int(payload.get("expires", 0)) and int(payload.get("expires", 0)) < _now():
        return False, "license expired"
    _license_path(root).write_text(json.dumps({"key": key, "payload": payload}), encoding="utf-8")
    return True, "license activated"


def is_licensed(root=None) -> bool:
    path = _license_path(root)
    if not path.exists():
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    payload = data.get("payload", {})
    # Re-verify stored key; a corrupted file must not raise out of a probe.
    try:
        raw = base64.urlsafe_b64decode(str(data.get("key", "")).strip().encode("ascii") + b"==")
        obj = json.loads(raw.decode("utf-8"))
    except ValueError:
        return False
    if not _verify_signature(obj.get("payload", {}), obj.get("sig", "")):
        return False
    if obj.get("payload", {}).get("hardware_id") != hardware_id():
        return False
    expires = int(payload.get("expires", 0))
    return not (expires and expires < _now())


def check_access(root=None) -> tuple[bool, str]:
    """Return (allowed, reason). allowed=True means the app may run."""
    if is_licensed(root):
        return True, "licensed"
    ok, remaining = trial_status(root)
    if ok:
        days = remaining // 86400
        return True, f"trial ({days}d remaining)"
    return False, "trial expired; activate a license with `aivoice license activate <key>`"


def generate_key(hardware_id_value: str, expires: int = 0) -> str:
    """Helper for issuing keys (vendor-side). Not shipped to end users."""
    payload = {"hardware_id": hardware_id_value, "expires": expires, "issued": _now()}
    msg = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    sig = hmac.new(_SIGNING_SECRET, msg, hashlib.sha256).hexdigest()
    obj = {"payload": payload, "sig": sig}
    return base64.urlsafe_b64encode(json.dumps(obj).encode("utf-8")).decode("ascii").rstrip("=")


__all__ = [
    "TRIAL_DAYS",
    "activate",
    "check_access",
    "generate_key",
    "hardware_id",
    "is_licensed",
    "trial_status",
]