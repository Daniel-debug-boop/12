"""Sample-rate conversion helpers.

`soxr` is a small, high-quality, BSD-licensed resampler and is our default.
A numpy linear fallback keeps the module importable in constrained installs
(quality is lower but perfectly usable for 48k -> 16k speech).
"""

from __future__ import annotations

import numpy as np

try:  # pragma: no cover - exercised implicitly
    import soxr as _soxr
except Exception:  # noqa: BLE001
    _soxr = None


def resample(x: np.ndarray, sr_in: int, sr_out: int, *, quality: str = "HQ") -> np.ndarray:
    """One-shot resample of a mono float32 signal."""
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    if sr_in == sr_out or x.size == 0:
        return x
    if _soxr is not None:
        return np.asarray(_soxr.resample(x, sr_in, sr_out, quality=quality), dtype=np.float32)
    n_out = round(x.size * sr_out / sr_in)
    if n_out <= 0:
        return np.zeros(0, dtype=np.float32)
    xp = np.arange(x.size, dtype=np.float64) / sr_in
    fp = np.arange(n_out, dtype=np.float64) / sr_out
    return np.interp(fp, xp, x).astype(np.float32)


class StreamResampler:
    """Stateful resampler for block-wise streams (no per-block edge clicks)."""

    def __init__(self, sr_in: int, sr_out: int, channels: int = 1) -> None:
        self.sr_in = sr_in
        self.sr_out = sr_out
        self.channels = channels
        self._stream = None
        self._phase = 0.0
        if sr_in == sr_out:
            return
        if _soxr is not None:
            self._stream = _soxr.ResampleStream(
                sr_in, sr_out, channels, dtype="float32", quality="HQ"
            )

    def process(self, x: np.ndarray, last: bool = False) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32).reshape(-1)
        if self.sr_in == self.sr_out:
            return x
        if self._stream is not None:
            return np.asarray(self._stream.resample_chunk(x, last=last), dtype=np.float32)
        # Linear fallback with phase continuity.
        ratio = self.sr_out / self.sr_in
        n_out = int(np.floor((x.size - self._phase) * ratio))
        if n_out <= 0:
            self._phase -= x.size
            return np.zeros(0, dtype=np.float32)
        src_idx = self._phase + np.arange(n_out) / ratio
        out = np.interp(src_idx, np.arange(x.size), x).astype(np.float32)
        self._phase = src_idx[-1] + 1.0 / ratio - x.size
        return out

    def reset(self) -> None:
        self._phase = 0.0
        if self._stream is not None:
            self._stream = _soxr.ResampleStream(
                self.sr_in, self.sr_out, self.channels, dtype="float32", quality="HQ"
            )

    def flush(self) -> np.ndarray:
        """Drain the resampler's internal delay line at end of stream."""
        if self.sr_in == self.sr_out or self._stream is None:
            return np.zeros(0, dtype=np.float32)
        return np.asarray(self._stream.resample_chunk(np.zeros(0, np.float32), last=True), dtype=np.float32)


__all__ = ["StreamResampler", "resample"]
