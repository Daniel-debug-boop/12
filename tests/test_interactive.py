"""Interactive (real TTY) behaviour of `aivoice setup` and `aivoice consent`.

These drive the CLI through a pseudo-terminal with the standard library, so the
`sys.stdin.isatty()` branches that a piped invocation never reaches are actually
exercised. Synchronisation is prompt-driven (wait for a marker, then answer) and
every run has a hard deadline, so a hang fails fast instead of blocking CI.
"""

from __future__ import annotations

import os
import pty
import select
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]

# The wizard prints one `select [1-N] ...` prompt per device question.
DEVICE_PROMPT = b"select [1-"
CONSENT_PROMPT = b"Type 'yes' to record this consent: "

# Ctrl-D: end-of-file on a canonical terminal line.
EOF = b"\x04"


def _env(root: Path) -> dict[str, str]:
    env = dict(os.environ)
    env["AIVOICE_ROOT"] = str(root)
    env["PYTHONUNBUFFERED"] = "1"
    env.pop("COLUMNS", None)
    return env


def _run_tty(
    args: list[str],
    exchanges: list[tuple[bytes, bytes]],
    env: dict[str, str],
    timeout: float = 45.0,
) -> tuple[int, str]:
    """Run `python -m aivoice <args>` on a pty, answering each prompt marker.

    `exchanges` is ordered: wait until the marker appears in the output, then
    write the reply. Returns (exit status, combined output).
    """
    master, slave = pty.openpty()
    proc = subprocess.Popen(
        [sys.executable, "-m", "aivoice", *args],
        stdin=slave,
        stdout=slave,
        stderr=slave,
        env=env,
        close_fds=True,
        start_new_session=True,
    )
    os.close(slave)
    out = bytearray()
    pending = list(exchanges)
    cursor = 0
    deadline = time.monotonic() + timeout
    try:
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                proc.kill()
                proc.wait(timeout=5)
                raise AssertionError(
                    "interactive run timed out after "
                    f"{timeout}s; output so far:\n{bytes(out).decode(errors='replace')}"
                )
            ready, _, _ = select.select([master], [], [], min(0.1, remaining))
            if ready:
                try:
                    chunk = os.read(master, 4096)
                except OSError:  # EIO once the child closes the terminal
                    chunk = b""
                if chunk:
                    out += chunk
                    if pending:
                        marker, reply = pending[0]
                        index = bytes(out).find(marker, cursor)
                        if index != -1:
                            cursor = index + len(marker)
                            pending.pop(0)
                            try:
                                os.write(master, reply)
                            except OSError:
                                pass
                    continue
                if proc.poll() is not None:
                    break
            elif proc.poll() is not None:
                break
        status = proc.wait(timeout=10)
    finally:
        os.close(master)
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
    return status, bytes(out).decode(errors="replace")


def _aivoice(args: list[str], env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "aivoice", *args],
        cwd=REPO,
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def _write_reference(path: Path) -> Path:
    path.write_bytes(b"RIFF....WAVEfmt pty-reference-for-consent")
    return path


# --------------------------------------------------------------------------- #
# aivoice setup on a terminal
# --------------------------------------------------------------------------- #


def test_setup_interactive_writes_entered_values(tmp_path: Path) -> None:
    root = tmp_path / "root"
    env = _env(root)

    status, output = _run_tty(
        ["setup", "--simulate"],
        [(DEVICE_PROMPT, b"2\n"), (DEVICE_PROMPT, b"1\n")],
        env,
    )

    assert status == 0, output
    assert "Traceback" not in output
    # The interactive branch really ran: the questions were rendered on the tty.
    assert "Choose the microphone AIVoice should listen to" in output
    assert "Choose where AIVoice should write speech" in output
    config = (root / "config" / "default.yaml").read_text()
    # Prompt answers: input option 2, output option 1.
    assert "input_device: AI_Clean_Microphone" in config
    assert "output_device: Simulated Headphones" in config

    # ... and the values round-trip through the CLI.
    loaded = _aivoice(["config"], env)
    assert loaded.returncode == 0, loaded.stderr
    assert "AI_Clean_Microphone" in loaded.stdout
    assert "Simulated Headphones" in loaded.stdout


def test_setup_interactive_twice_is_idempotent(tmp_path: Path) -> None:
    root = tmp_path / "root"
    env = _env(root)
    exchanges = [(DEVICE_PROMPT, b"2\n"), (DEVICE_PROMPT, b"3\n")]

    first, out1 = _run_tty(["setup", "--simulate"], exchanges, env)
    before = (root / "config" / "default.yaml").read_bytes()
    second, out2 = _run_tty(["setup", "--simulate"], exchanges, env)
    after = (root / "config" / "default.yaml").read_bytes()

    assert first == 0 and second == 0, out1 + out2
    assert before == after, "a second interactive run changed the config bytes"
    assert "Simulated Speakers" in before.decode()


def test_setup_interactive_empty_answers_take_defaults(tmp_path: Path) -> None:
    root = tmp_path / "root"
    env = _env(root)
    status, output = _run_tty(
        ["setup", "--simulate"],
        [(DEVICE_PROMPT, b"\n"), (DEVICE_PROMPT, b"\n")],
        env,
    )

    assert status == 0, output
    assert "Traceback" not in output
    config = (root / "config" / "default.yaml").read_text()
    assert "input_device: Simulated Microphone" in config
    assert "output_device: AI_Virtual_Mic" in config


def test_setup_interactive_eof_does_not_hang_or_traceback(tmp_path: Path) -> None:
    root = tmp_path / "root"
    env = _env(root)
    status, output = _run_tty(
        ["setup", "--simulate"],
        [(DEVICE_PROMPT, EOF), (DEVICE_PROMPT, EOF)],
        env,
        timeout=30.0,
    )

    # EOF at a device prompt accepts the default rather than deadlocking.
    assert status == 0, output
    assert "Traceback" not in output
    assert (root / "config" / "default.yaml").exists()


# --------------------------------------------------------------------------- #
# aivoice consent grant on a terminal
# --------------------------------------------------------------------------- #


def _grant_args(tmp_path: Path) -> list[str]:
    reference = _write_reference(tmp_path / "reference.wav")
    return [
        "consent",
        "grant",
        "--reference",
        str(reference),
        "--backend",
        "expressive-worker:openvoice-runner",
    ]


def _records(env: dict[str, str]) -> tuple[int, str]:
    result = _aivoice(["consent", "list"], env)
    return result.returncode, result.stdout.strip()


def test_consent_prompt_affirmative_records(tmp_path: Path) -> None:
    env = _env(tmp_path / "root")
    status, output = _run_tty(_grant_args(tmp_path), [(CONSENT_PROMPT, b"yes\n")], env)
    assert status == 0, output
    assert "I confirm that" in output, "the acknowledgment text was not shown"
    assert "recorded consent" in output
    assert "Disclosure:" in output

    code, listing = _records(env)
    assert code == 0
    assert "expressive-worker:openvoice-runner" in listing
    assert "reference.wav" in listing

    shown = _aivoice(["consent", "show"], env)
    assert '"reference_sha256"' in shown.stdout
    assert '"ack_text_version"' in shown.stdout
    assert '"acknowledged_at"' in shown.stdout


@pytest.mark.parametrize(
    ("reply", "label"),
    [(b"no\n", "negative"), (b"\n", "empty"), (EOF, "eof"), (b"YES please\n", "inexact")],
)
def test_consent_prompt_refusal_writes_no_record(
    tmp_path: Path, reply: bytes, label: str
) -> None:
    env = _env(tmp_path / "root")
    status, output = _run_tty(_grant_args(tmp_path), [(CONSENT_PROMPT, reply)], env)
    assert status == 1, f"{label}: expected refusal, got {status}\n{output}"
    assert "Type 'yes' to record this consent" in output
    assert "consent not recorded" in output
    assert "Traceback" not in output

    code, listing = _records(env)
    assert code == 0
    assert listing == "no consent records", f"{label} wrote a record: {listing}"


def test_cloning_stays_blocked_after_refusal(tmp_path: Path) -> None:
    env = _env(tmp_path / "root")
    reference = _write_reference(tmp_path / "reference.wav")
    clone_cfg = tmp_path / "clone.yaml"
    clone_cfg.write_text(
        "tts:\n"
        "  backend: piper\n"
        "  expressive_worker_command: "
        '["openvoice-runner", "--ref", "{ref}", "--out", "{out}"]\n'
        f"  voice_ref: {reference}\n"
    )
    status, output = _run_tty(_grant_args(tmp_path), [(CONSENT_PROMPT, b"no\n")], env)
    assert status == 1, output

    said = _aivoice(["say", "hello", "--config", str(clone_cfg)], env)
    assert said.returncode == 1
    assert "no consent is recorded" in said.stderr + said.stdout
