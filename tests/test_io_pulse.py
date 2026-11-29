from __future__ import annotations

import subprocess
from types import SimpleNamespace

from aivoice.audio import io as aio


def _fake_run(stdout: str, returncode: int = 0):
    def run(*_args, **_kwargs):
        return SimpleNamespace(returncode=returncode, stdout=stdout, stderr="")

    return run


def test_pactl_sinks_parses_short_output(monkeypatch) -> None:
    out = "0\talsa_output.usb\tmodule-alsa-card.c\ts16le 2ch 48000Hz\tRUNNING\n"
    monkeypatch.setattr(aio.shutil, "which", lambda _name: "/usr/bin/pactl")
    monkeypatch.setattr(aio.subprocess, "run", _fake_run(out))
    sinks = aio.pactl_sinks()
    assert isinstance(sinks, list)
    assert any("alsa_output.usb" in s for s in sinks)


def test_pactl_sources_parses_short_output(monkeypatch) -> None:
    out = "1\talsa_input.usb\tmodule-alsa-card.c\ts16le 1ch 16000Hz\tSUSPENDED\n"
    monkeypatch.setattr(aio.shutil, "which", lambda _name: "/usr/bin/pactl")
    monkeypatch.setattr(aio.subprocess, "run", _fake_run(out))
    sources = aio.pactl_sources()
    assert isinstance(sources, list)
    assert any("alsa_input.usb" in s for s in sources)


def test_pactl_returns_empty_when_the_server_is_gone(monkeypatch) -> None:
    def boom(*_a, **_k):
        raise FileNotFoundError("pactl not installed")

    monkeypatch.setattr(aio.subprocess, "run", boom)
    assert aio.pactl_sinks() == []
    assert aio.pactl_sources() == []


def test_pactl_tolerates_a_failing_command(monkeypatch) -> None:
    monkeypatch.setattr(aio.shutil, "which", lambda _name: "/usr/bin/pactl")
    monkeypatch.setattr(aio.subprocess, "run", _fake_run("", returncode=1))
    assert aio.pactl_sinks() == []
    assert aio.pactl_sources() == []


def test_subprocess_timeout_is_not_fatal(monkeypatch) -> None:
    def timeout(*_a, **_k):
        raise subprocess.TimeoutExpired(cmd="pactl", timeout=3)

    monkeypatch.setattr(aio.subprocess, "run", timeout)
    assert aio.pactl_sinks() == []
