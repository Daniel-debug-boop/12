from __future__ import annotations

import logging
import sys

from aivoice.logging_setup import _Formatter, setup_logging


def test_setup_logging_sets_level_and_quiets_libraries() -> None:
    setup_logging("DEBUG")
    assert logging.getLogger().level == logging.DEBUG
    assert logging.getLogger("httpx").level == logging.WARNING
    assert logging.getLogger("onnxruntime").level == logging.WARNING

    setup_logging("WARNING", quiet=True)
    assert logging.getLogger().level == logging.WARNING
    assert logging.getLogger("aivoice").level == logging.WARNING


def test_unknown_level_falls_back_to_info() -> None:
    setup_logging("NOT-A-LEVEL")
    assert logging.getLogger().level == logging.INFO


def test_formatter_is_compact_and_includes_tracebacks() -> None:
    formatter = _Formatter()
    record = logging.LogRecord("aivoice.stt", logging.INFO, __file__, 3, "loaded %s", ("tiny",), None)
    line = formatter.format(record)
    assert "stt" in line and "loaded tiny" in line
    assert line.count("\n") == 0

    try:
        raise ValueError("bad frame")
    except ValueError:
        record = logging.LogRecord(
            "aivoice.stt", logging.ERROR, __file__, 4, "failed", None, sys.exc_info()
        )
    text = formatter.format(record)
    assert "failed" in text
    assert "ValueError: bad frame" in text
