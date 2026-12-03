"""Typed exception hierarchy.

Every failure the user can act on should be one of these with a `hint`
attribute, so the CLI can print a fix instead of a traceback.
"""

from __future__ import annotations


class AIVoiceError(Exception):
    """Base class for all expected, user-actionable failures."""

    def __init__(self, message: str, *, hint: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.hint = hint

    def __str__(self) -> str:  # pragma: no cover - trivial
        return f"{self.message}\n  hint: {self.hint}" if self.hint else self.message


class ConfigError(AIVoiceError):
    pass


class ModelMissingError(AIVoiceError):
    pass


class AudioDeviceError(AIVoiceError):
    pass


class VirtualMicError(AIVoiceError):
    pass


class StageError(AIVoiceError):
    pass


class Cancelled(StageError):
    """Raised internally when a newer utterance supersedes in-flight work."""


class AudioRecoveryError(AIVoiceError):
    """Raised when audio device recovery is exhausted (stream cannot be reopened)."""
