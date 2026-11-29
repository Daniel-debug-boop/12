"""Logging setup: one compact line per event, per-stage child loggers."""

from __future__ import annotations

import logging
import sys

LEVELS = {"DEBUG": logging.DEBUG, "INFO": logging.INFO, "WARNING": logging.WARNING, "ERROR": logging.ERROR}


class _Formatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        ts = self.formatTime(record, "%H:%M:%S")
        name = record.name.removeprefix("aivoice.")
        msg = record.getMessage()
        if record.exc_info and not record.exc_text:
            record.exc_text = self.formatException(record.exc_info)
        if record.exc_text:
            msg = f"{msg}\n{record.exc_text}"
        return f"{ts} {record.levelname[0]} {name:<10} {msg}"


def setup_logging(level: str = "INFO", *, quiet: bool = False) -> None:
    root = logging.getLogger()
    root.handlers.clear()
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(_Formatter())
    root.addHandler(handler)
    root.setLevel(LEVELS.get(level.upper(), logging.INFO))
    if quiet:
        logging.getLogger("aivoice").setLevel(logging.WARNING)
    # Third-party noise control.
    for noisy in ("httpx", "urllib3", "faster_whisper", "onnxruntime", "huggingface_hub"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
