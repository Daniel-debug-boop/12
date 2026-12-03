"""Redacted diagnostics bundle for support tickets.

Collects environment, version, install and health information into one zip so a
user can send a single file when something breaks. It deliberately never
includes audio, transcripts, model weights or credentials: the microphone is
the most sensitive input this program touches, and a support bundle must not be
the thing that leaks it.
"""

from __future__ import annotations

import dataclasses
import json
import os
import platform
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

from . import __version__
from .config import Config, dump_config

_SECRET_HINTS = ("key", "token", "secret", "password", "credential", "passwd")
_PACKAGES = (
    "numpy",
    "onnxruntime",
    "faster-whisper",
    "piper-tts",
    "kokoro-onnx",
    "sounddevice",
    "soundfile",
    "soxr",
    "llama-cpp-python",
    "PyYAML",
)
_MAX_LOG_LINES = 200
_MAX_METRICS_LINES = 500

_README = """AIVoice diagnostics bundle
=========================

Contents:
  diagnostics.json      environment, versions, model state and doctor results
  config.redacted.yaml  effective configuration (secret-like values removed)
  metrics.tail.jsonl    last latency samples, when a metrics file exists
  logs/*.tail           tails of local log files, when they exist

This bundle never contains audio recordings, transcripts, model weights or
credentials. Review diagnostics.json before sharing it: paths and device names
are included because they are what a support engineer needs.
"""


def _redact(value: Any, key: str = "") -> Any:
    """Recursively blank any value whose key looks like a secret."""
    if key and any(hint in key.lower() for hint in _SECRET_HINTS):
        return "<redacted>"
    if isinstance(value, dict):
        return {str(k): _redact(v, str(k)) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_redact(v) for v in value]
    return value


def _redact_yaml(text: str) -> str:
    lines: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#") or ":" not in stripped:
            lines.append(line)
            continue
        key, _, rest = stripped.partition(":")
        if any(hint in key.lower() for hint in _SECRET_HINTS) and rest.strip():
            indent = line[: len(line) - len(line.lstrip())]
            lines.append(f"{indent}{key}: <redacted>")
        else:
            lines.append(line)
    return "\n".join(lines) + "\n"


def _package_versions() -> dict[str, str]:
    import importlib.metadata as md

    out: dict[str, str] = {}
    for name in _PACKAGES:
        try:
            out[name] = md.version(name)
        except md.PackageNotFoundError:
            out[name] = "not installed"
        except Exception as exc:  # noqa: BLE001 - metadata can be malformed
            out[name] = f"error: {type(exc).__name__}"
    return out


def _tail(path: Path, limit: int) -> str:
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            lines = fh.readlines()[-limit:]
    except OSError as exc:
        return f"could not read {path}: {exc}\n"
    return "".join(lines)


def _doctor_rows(cfg: Config) -> list[dict[str, str]]:
    try:
        from .cli import _doctor_checks

        return [
            {"status": status, "check": check, "detail": detail}
            for status, check, detail in _doctor_checks(cfg)
        ]
    except Exception as exc:  # noqa: BLE001 - a broken doctor must not break the bundle
        return [{"status": "error", "check": "doctor", "detail": f"{type(exc).__name__}: {exc}"}]


def collect(cfg: Config) -> dict:
    """Build the diagnostics payload (no file I/O beyond reading metrics)."""
    try:
        from .download import MODELS_DIR, models_present

        models_dir = str(MODELS_DIR)
        present = models_present(cfg)
    except Exception as exc:  # noqa: BLE001
        models_dir = "unknown"
        present = False
        _ = exc

    return {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "aivoice_version": __version__,
        "python": sys.version.split()[0],
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "cpus": os.cpu_count(),
        },
        "environment": {
            "AIVOICE_ROOT": os.environ.get("AIVOICE_ROOT"),
            "HF_TOKEN_set": bool(os.environ.get("HF_TOKEN")),
            "in_container": Path("/.dockerenv").exists(),
        },
        "packages": _package_versions(),
        "models_dir": models_dir,
        "models_present": present,
        "config": _redact(dataclasses.asdict(cfg)),
        "doctor": _doctor_rows(cfg),
    }


def write_bundle(cfg: Config, out: Path | None = None) -> Path:
    """Write the diagnostics zip and return its path."""
    stamp = time.strftime("%Y%m%d-%H%M%S")
    dest = Path(out).expanduser() if out is not None else (
        cfg.resolve("out") / f"aivoice-support-{stamp}.zip"
    )
    dest.parent.mkdir(parents=True, exist_ok=True)

    payload = collect(cfg)
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("diagnostics.json", json.dumps(payload, indent=2, sort_keys=True))
        zf.writestr("README.txt", _README)
        zf.writestr("config.redacted.yaml", _redact_yaml(dump_config(cfg)))

        metrics = Path(cfg.resolve(cfg.runtime.metrics_jsonl))
        if metrics.exists():
            zf.writestr("metrics.tail.jsonl", _tail(metrics, _MAX_METRICS_LINES))

        log_dir = Path(cfg.resolve("logs"))
        if log_dir.is_dir():
            for log_file in sorted(log_dir.glob("*.log"))[:5]:
                zf.writestr(f"logs/{log_file.name}.tail", _tail(log_file, _MAX_LOG_LINES))
    return dest


__all__ = ["collect", "write_bundle"]
