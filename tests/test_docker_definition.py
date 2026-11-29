"""Static checks on the container definition.

The Docker job only runs on a runner with a daemon, and a broken ENTRYPOINT path
fails there as a bare exit 127 after a full image build. These checks catch that
class of mistake without building anything.
"""

from __future__ import annotations

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DOCKERFILE = (REPO / "Dockerfile").read_text()


def _copy_destinations() -> set[str]:
    return {
        dest
        for _src, dest in re.findall(r"^COPY\s+(\S+)\s+(\S+)\s*$", DOCKERFILE, re.MULTILINE)
    }


def test_entrypoint_path_exists_in_the_image() -> None:
    match = re.search(r'ENTRYPOINT\s*\[\s*"([^"]+)"', DOCKERFILE)
    assert match, "Dockerfile has no exec-form ENTRYPOINT"
    entrypoint = match.group(1)
    # `COPY . .` lands files in /app, not at the filesystem root: the exact path
    # must be a COPY destination or a path created by RUN.
    assert entrypoint in _copy_destinations(), (
        f"ENTRYPOINT {entrypoint!r} is never copied there; "
        "docker run would fail with exit 127"
    )


def test_entrypoint_is_executable() -> None:
    entrypoint = re.search(r'ENTRYPOINT\s*\[\s*"([^"]+)"', DOCKERFILE).group(1)  # type: ignore[union-attr]
    assert re.search(
        rf"chmod\s+\S*\s*{re.escape(entrypoint)}", DOCKERFILE
    ), "the entrypoint script is not chmod +x inside the image"


def test_container_program_name_is_not_documented_twice() -> None:
    """The entrypoint already execs `aivoice`; `docker run IMAGE aivoice ...` is wrong."""
    text = DOCKERFILE + (REPO / "README.md").read_text()
    assert not re.search(r"aivoice:?[\w.-]*\s+aivoice\s+(?:once|run|say|config)\b", text), (
        "documented command passes `aivoice` twice; the entrypoint already adds it"
    )


def test_healthcheck_uses_the_installed_cli() -> None:
    assert re.search(r'HEALTHCHECK[\s\S]*?CMD\s*\[\s*"aivoice"', DOCKERFILE), (
        "HEALTHCHECK should invoke the installed `aivoice` binary"
    )
