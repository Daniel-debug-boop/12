"""What licence obligations this installation actually carries.

The Python code in this repository is MIT. The default speech engine is not:
``piper-tts`` is GPL-3.0-or-later, and because the process imports it in the
same address space the combined work is GPL. That is a fact about the installed
dependency set, not about this file, so it is detected instead of assumed.

``aivoice license`` prints the detected position and `aivoice doctor` reports
it, which means an operator can see which obligation ships with the binary they
are handing to a customer. The legal *decision* (docs/LEGAL.md option A, B or C)
belongs to the owner; this module only makes the current state unambiguous and
machine-checkable.
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib import metadata

GPL_ENGINE_DIST = "piper-tts"
GPL_ENGINE_LICENSE = "GPL-3.0-or-later"
CORE_LICENSE = "MIT"
LEGAL_DOC = "docs/LEGAL.md"


@dataclass(frozen=True)
class Position:
    """The detected licence position of one installation."""

    gpl_engine_version: str | None

    @property
    def combined_work(self) -> bool:
        """True when a GPL engine is installed alongside this package."""
        return self.gpl_engine_version is not None

    @property
    def label(self) -> str:
        if self.combined_work:
            return f"{GPL_ENGINE_LICENSE} combined work ({GPL_ENGINE_DIST} linked)"
        return f"{CORE_LICENSE} only (no GPL engine installed)"

    @property
    def obligations(self) -> tuple[str, ...]:
        if not self.combined_work:
            return (
                "no copyleft obligation from the default engine; third-party model terms still apply",
            )
        return (
            f"distributing this build requires conveying the corresponding source of {GPL_ENGINE_DIST} and of this package under the GPL",
            "a proprietary binary or container built from it may not be shipped",
            f"see {LEGAL_DOC} for the recorded position and the options",
        )

    def as_dict(self) -> dict[str, object]:
        return {
            "combined_work": self.combined_work,
            "label": self.label,
            "gpl_engine": GPL_ENGINE_DIST if self.combined_work else None,
            "gpl_engine_version": self.gpl_engine_version,
            "obligations": list(self.obligations),
        }


def detect(gpl_engine_version: str | None = None) -> Position:
    """Detect the installed engine. Pass a version to skip the metadata lookup."""
    if gpl_engine_version is None:
        try:
            gpl_engine_version = metadata.version(GPL_ENGINE_DIST)
        except metadata.PackageNotFoundError:
            gpl_engine_version = None
    return Position(gpl_engine_version=gpl_engine_version)


def describe(position: Position | None = None) -> str:
    pos = position or detect()
    lines = [f"licensing: {pos.label}"]
    if pos.combined_work:
        lines.append(f"  engine:  {GPL_ENGINE_DIST} {pos.gpl_engine_version} ({GPL_ENGINE_LICENSE})")
    lines.extend(f"  - {item}" for item in pos.obligations)
    if pos.combined_work:
        lines.append(
            "  to install without it: bash scripts/install.sh --license-mode mit "
            "(see docs/LEGAL.md for options A/B/C)"
        )
    return "\n".join(lines)


__all__ = [
    "CORE_LICENSE",
    "GPL_ENGINE_DIST",
    "GPL_ENGINE_LICENSE",
    "LEGAL_DOC",
    "Position",
    "describe",
    "detect",
]
