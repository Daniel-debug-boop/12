"""Voice activity detection and utterance segmentation.

Two backends, same interface:

* `silero` - the official Silero VAD ONNX model (~640 KB int8), run directly on
  onnxruntime. We deliberately do NOT install the `silero-vad` pip package in
  the default profile because it pulls in ~900 MB of torch for a 640 KB model.
* `energy` - adaptive-RMS fallback that works anywhere.

The segmenter is a small state machine with pre-roll, hysteresis and a hard
maximum utterance length, so a cough does not trigger STT and a monologue does
not grow without bound.
"""

from __future__ import annotations

import logging
import math
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..config import VadConfig

log = logging.getLogger(__name__)

FRAME_SAMPLES_16K = 512  # Silero v5 requires exactly 512 @ 16 kHz


@dataclass
class SpeechSegment:
    audio: np.ndarray  # float32 mono @ sample_rate
    start_s: float
    end_s: float  # when the VAD made the decision (end of the silence window)
    sample_rate: int = 16000
    # When the last speech sample actually occurred. Latency must be measured
    # from here: the silence window is time the user already waited through.
    speech_end_s: float | None = None

    @property
    def duration_s(self) -> float:
        return len(self.audio) / float(self.sample_rate)


class SileroVad:
    """Thin, dependency-light wrapper around the Silero VAD ONNX graph."""

    def __init__(self, model_path: str | Path, sample_rate: int = 16000, threads: int = 1) -> None:
        import onnxruntime as ort

        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(path)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, threads)
        opts.inter_op_num_threads = 1
        opts.log_severity_level = 3
        self.session = ort.InferenceSession(
            str(path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self.sample_rate = sample_rate
        self._in_names = {i.name for i in self.session.get_inputs()}
        self._out_names = [o.name for o in self.session.get_outputs()]
        self._mode = "state" if "state" in self._in_names else "hc"
        self._sr = np.array(sample_rate, dtype=np.int64)
        self.reset()

    def reset(self) -> None:
        if self._mode == "state":
            self._state = np.zeros((2, 1, 128), dtype=np.float32)
        else:
            self._h = np.zeros((2, 1, 64), dtype=np.float32)
            self._c = np.zeros((2, 1, 64), dtype=np.float32)

    def prob(self, frame: np.ndarray) -> float:
        x = np.asarray(frame, dtype=np.float32).reshape(-1)
        # Silero's graph only accepts exact 30 ms windows (512 @ 16 kHz). The
        # last frame of a file is usually short, so pad it instead of crashing.
        need = 512 if self.sample_rate == 16000 else int(self.sample_rate * 0.03)
        if x.size < need:
            x = np.pad(x, (0, need - x.size))
        elif x.size > need:
            x = x[:need]
        x_in = x.reshape(1, -1)
        if self._mode == "state":
            out = self.session.run(None, {"input": x_in, "state": self._state, "sr": self._sr})
            self._state = out[1]
            return float(np.asarray(out[0]).reshape(-1)[0])
        out = self.session.run(None, {"input": x_in, "h": self._h, "c": self._c, "sr": self._sr})
        self._h, self._c = out[1], out[2]
        return float(np.asarray(out[0]).reshape(-1)[0])


class EnergyVad:
    """Adaptive RMS gate exposed through the same 0..1 probability API."""

    def __init__(self, sample_rate: int = 16000, floor_dbfs: float = -62.0) -> None:
        self.sample_rate = sample_rate
        self.floor = floor_dbfs

    def reset(self) -> None:
        pass

    def prob(self, frame: np.ndarray) -> float:
        x = np.asarray(frame, dtype=np.float32).reshape(-1)
        rms = float(np.sqrt(np.mean(x * x) + 1e-12))
        db = 20.0 * math.log10(rms + 1e-9)
        # Track the noise floor downward quickly, upward very slowly.
        if db < self.floor:
            self.floor = 0.9 * self.floor + 0.1 * db
        else:
            self.floor = 0.999 * self.floor + 0.001 * db
        self.floor = max(-90.0, min(-20.0, self.floor))
        return float(np.clip((db - (self.floor + 6.0)) / 12.0, 0.0, 1.0))


class VadSegmenter:
    """Frame-in / utterance-out state machine with pre-roll and hysteresis."""

    def __init__(
        self,
        cfg: VadConfig,
        sample_rate: int = 16000,
        *,
        on_speech_start: Callable[[], None] | None = None,
        frame_samples: int | None = None,
    ) -> None:
        self.cfg = cfg
        self.sample_rate = sample_rate
        self.frame_samples = frame_samples or (FRAME_SAMPLES_16K if sample_rate == 16000 else int(sample_rate * 0.032))
        self.on_speech_start = on_speech_start
        self.vad = self._build_backend(cfg)
        self._preroll: deque[np.ndarray] = deque(
            maxlen=max(1, round(cfg.pre_roll_ms / 1000 * sample_rate / self.frame_samples))
        )
        self._speech: list[np.ndarray] = []
        self._speech_samples = 0
        self._silence_samples = 0
        self._pos = 0
        self._start_sample = 0
        self._speaking = False
        self._last_prob = 0.0
        self._min_silence = int(cfg.min_silence_ms * sample_rate / 1000)
        self._min_speech = int(cfg.min_speech_ms * sample_rate / 1000)
        self._max_speech = int(cfg.max_utterance_s * sample_rate)
        # ~0.75 s of probability history, used only to decide the tail window.
        self._recent: deque[float] = deque(
            maxlen=max(8, round(0.75 * sample_rate / self.frame_samples))
        )
        self._last_silence_ms = int(cfg.min_silence_ms)

    def _build_backend(self, cfg: VadConfig):
        if cfg.backend == "none":
            return _AlwaysSpeech()
        if cfg.backend == "silero":
            try:
                from ..config import PROJECT_ROOT

                p = Path(cfg.model_path)
                p = p if p.is_absolute() else PROJECT_ROOT / p
                return SileroVad(p, self.sample_rate)
            except Exception as exc:  # noqa: BLE001
                log.warning("Silero VAD unavailable (%s); falling back to energy VAD", exc)
        return EnergyVad(self.sample_rate)

    # ------------------------------------------------------------------ #
    @property
    def is_speaking(self) -> bool:
        return self._speaking

    @property
    def last_prob(self) -> float:
        return self._last_prob

    @property
    def silence_window_ms(self) -> int:
        """The tail window the last endpoint decision used."""
        return self._last_silence_ms

    def warmup(self) -> None:
        """Run the VAD graph on silence so the first real frame is not cold."""
        silence = np.zeros(self.frame_samples, dtype=np.float32)
        try:
            for _ in range(2):
                self.vad.prob(silence)
        except Exception as exc:  # noqa: BLE001 - warmup must never block startup
            log.warning("VAD warmup failed: %s", exc)
        self.vad.reset()

    def _silence_target(self) -> int:
        """Adaptive endpointing: short tail after steady speech, longer if hesitant."""
        base = int(self.cfg.min_silence_ms)
        if not getattr(self.cfg, "adaptive_endpoint", True) or len(self._recent) < 8:
            self._last_silence_ms = base
            return self._min_silence
        end_threshold = max(0.0, self.cfg.threshold - self.cfg.hysteresis)
        # Judge hesitation on the speech *before* the current silence run;
        # otherwise the tail itself counts as a dropout and every endpoint looks
        # hesitant. Excluding it keeps the decision stable while the run grows.
        silent_frames = min(len(self._recent), self._silence_samples // self.frame_samples)
        considered = list(self._recent)[: len(self._recent) - silent_frames]
        if len(considered) < 8:
            self._last_silence_ms = base
            return self._min_silence
        dropouts = sum(1 for p in considered if p < end_threshold) / len(considered)
        # 100 ms is the most this corpus tolerates: a 150 ms trim clipped the
        # tail of "actress" because the final fricative sits at the threshold.
        self._last_silence_ms = max(200, base - 100) if dropouts <= 0.15 else base + 100
        return int(self._last_silence_ms * self.sample_rate / 1000)

    def set_min_silence_ms(self, ms: float) -> None:
        self.cfg.min_silence_ms = int(ms)
        self._min_silence = int(ms * self.sample_rate / 1000)

    def feed(self, frame: np.ndarray) -> list[SpeechSegment]:
        frame = np.asarray(frame, dtype=np.float32).reshape(-1)
        if frame.size == 0:
            return []
        prob = self.vad.prob(frame)
        self._last_prob = prob
        self._recent.append(prob)
        self._pos += frame.size
        out: list[SpeechSegment] = []

        if not self._speaking:
            self._preroll.append(frame.copy())
            if prob >= self.cfg.threshold:
                self._speaking = True
                self._silence_samples = 0
                # Hesitation is judged on the current utterance only.
                self._recent.clear()
                self._speech = list(self._preroll)
                self._speech_samples = sum(f.size for f in self._speech)
                self._start_sample = self._pos - self._speech_samples
                if self.on_speech_start:
                    try:
                        self.on_speech_start()
                    except Exception:
                        log.exception("on_speech_start callback failed")
            return out

        self._speech.append(frame.copy())
        self._speech_samples += frame.size
        if prob < max(0.0, self.cfg.threshold - self.cfg.hysteresis):
            self._silence_samples += frame.size
        else:
            self._silence_samples = 0

        ended = self._silence_samples >= self._silence_target()
        forced = self._speech_samples >= self._max_speech
        if ended or forced:
            seg = self._finish(trim=not forced)
            if seg is not None:
                out.append(seg)
            if forced:
                # Keep a little context so the next utterance isn't clipped.
                tail = self._speech[-2:] if len(self._speech) >= 2 else []
                self._preroll.clear()
                self._preroll.extend(tail)
        return out

    def flush(self) -> list[SpeechSegment]:
        if not self._speaking:
            return []
        seg = self._finish(trim=True)
        return [seg] if seg is not None else []

    def reset(self) -> None:
        self.vad.reset()
        self._recent.clear()
        self._preroll.clear()
        self._speech.clear()
        self._speech_samples = 0
        self._silence_samples = 0
        self._speaking = False

    # ------------------------------------------------------------------ #
    def _finish(self, *, trim: bool) -> SpeechSegment | None:
        audio = np.concatenate(self._speech) if self._speech else np.zeros(0, np.float32)
        total = audio.size
        voiced = total - self._silence_samples
        kept_tail = 0
        if trim and self._silence_samples > 0:
            keep_tail = int(0.10 * self.sample_rate)
            cut = max(0, self._silence_samples - keep_tail)
            audio = audio[: max(0, total - cut)]
            kept_tail = min(keep_tail, audio.size)
        self._speaking = False
        self._speech = []
        self._speech_samples = 0
        self._silence_samples = 0
        self._preroll.clear()
        if voiced < self._min_speech or audio.size < self._min_speech:
            log.debug("discarding short blip: %.0f ms", 1000 * voiced / self.sample_rate)
            return None
        end_s = self._pos / self.sample_rate
        start_s = max(0.0, self._start_sample / self.sample_rate)
        speech_end_s = (self._start_sample + audio.size - kept_tail) / self.sample_rate
        return SpeechSegment(
            audio, start_s, end_s, self.sample_rate, speech_end_s=speech_end_s
        )


class _AlwaysSpeech:
    def prob(self, frame: np.ndarray) -> float:
        return 1.0

    def reset(self) -> None:
        pass


def build_segmenter(cfg: VadConfig, sample_rate: int = 16000, **kwargs) -> VadSegmenter:
    return VadSegmenter(cfg, sample_rate, **kwargs)


def segment_array(
    audio: np.ndarray, sample_rate: int, cfg: VadConfig, *, frame_samples: int = 512
) -> list[SpeechSegment]:
    """Offline helper used by bench/tests."""
    seg = VadSegmenter(cfg, sample_rate, frame_samples=frame_samples)
    out: list[SpeechSegment] = []
    for i in range(0, len(audio), frame_samples):
        out.extend(seg.feed(audio[i : i + frame_samples]))
    out.extend(seg.flush())
    return out


__all__ = ["EnergyVad", "SileroVad", "SpeechSegment", "VadSegmenter", "build_segmenter", "segment_array"]
