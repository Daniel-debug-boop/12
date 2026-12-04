"""Pipeline orchestration.

Live path (assistant / translate):

    mic -> fixed 512-sample frames -> VAD -> utterance
        -> denoise -> STT -> glossary repair -> fast-skip guard
        -> (LLM stream -> clause chunker) -> TTS -> virtual mic

Each stage runs on its own thread with a bounded queue. Work items carry a
generation number; when the user starts speaking again (`barge-in`) the
generation is bumped, playback is flushed, and in-flight LLM tokens are dropped
within one token.

File path (`process_file`) runs the same stages synchronously, which is what
`aivoice once`, `aivoice selftest` and `aivoice bench` use.
"""

from __future__ import annotations

import json
import logging
import queue
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .audio.io import AudioCapture, open_player, read_wav, resolve_input, write_wav
from .audio.vad import SpeechSegment, build_segmenter
from .autoprofile import ProfileWatcher
from .cloud import CloudClient, CloudError
from .config import Config
from .cue import Cue
from .errors import AIVoiceError, AudioRecoveryError, ModelMissingError, StageError
from .governor import QualityGovernor
from .hardware import detect_hardware
from .metrics import Metrics
from .ptt import KeyListener, PttSegmenter, PttSocket, StdinToggle
from .stages.denoise import build_denoiser
from .stages.llm import (
    Rewriter,
    _trim_runaway,
    clean_llm_text,
    partial_rewrite_is_viable,
    rewrite_preserves_content,
)
from .stages.stt import Transcriber, Transcript
from .stages.tts import Synthesizer
from .text.chunker import SentenceChunker
from .text.glossary import Glossary
from .text.guard import Action, decide

log = logging.getLogger(__name__)

FRAME = 512  # 32 ms @ 16 kHz, Silero's required chunk
# Shutdown marker handed down the stage chain. Workers exit on the marker, not
# on the stop flag, so an utterance flushed at stop still reaches STT and TTS.
_END: Any = object()


@dataclass
class Utterance:
    id: int
    audio: np.ndarray
    sample_rate: int
    end_ts: float  # perf_counter timestamp of end of speech
    generation: int


@dataclass
class TextJob:
    id: int
    text: str
    generation: int
    end_ts: float
    source: str = "llm"  # llm | skip


@dataclass
class FileResult:
    transcript: str = ""
    corrected: str = ""
    action: str = ""
    reason: str = ""
    output_text: str = ""
    output_wav: str = ""
    language: str = ""
    timings: dict = field(default_factory=dict)
    segments: int = 0


class Pipeline:
    def __init__(
        self,
        cfg: Config,
        *,
        metrics: Metrics | None = None,
        cloud: CloudClient | None = None,
    ) -> None:
        self.cfg = cfg
        self.cloud = cloud
        self.hardware_tier = detect_hardware().tier
        self.cloud_stages: CloudClient | None = None
        if cloud is None and cfg.cloud.url:
            self.cloud_stages = CloudClient(
                cfg.cloud.url,
                token=cfg.cloud.token or None,
                timeout=cfg.cloud.timeout_s,
                retries=cfg.cloud.retries,
            )
        self._stt_local_ready = False
        self._llm_local_ready = False
        self._tts_local_ready = False
        self.metrics = metrics or Metrics(cfg.resolve(cfg.runtime.metrics_jsonl))
        self.glossary = Glossary.load(cfg.resolve(cfg.llm.glossary_path))
        self.denoiser = build_denoiser(cfg.denoise)
        self.transcriber = Transcriber(cfg.stt, glossary_prompt=self.glossary.stt_prompt())
        self.governor = QualityGovernor(
            cfg.runtime.governor, apply=self._apply_governor_level
        )
        self._governor_llm_off = False
        self._lean_beam: int | None = None
        self.rewriter = Rewriter(cfg.llm)
        self.synthesizer = Synthesizer(cfg.tts)
        self.player: Any = None
        self.capture: Any = None
        self._prepared = False
        self._llm_prepared = False

        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._frame_q: queue.Queue[np.ndarray] = queue.Queue(maxsize=512)
        self._stt_q: queue.Queue[Utterance] = queue.Queue(maxsize=8)
        self._llm_q: queue.Queue[TextJob] = queue.Queue(maxsize=16)
        self._tts_q: queue.Queue[TextJob] = queue.Queue(maxsize=32)
        self._gen = 0
        self._gen_lock = threading.Lock()
        self._next_id = 0
        self._t0 = time.perf_counter()
        self._recovery = cfg.recovery
        # Pre-allocated framing buffer: capture blocks are appended by index and
        # consumed as views, so the hot path allocates no per-frame arrays.
        self._frame_buf = np.zeros(FRAME * 4, dtype=np.float32)
        self._frame_fill = 0
        # Shutdown ordering: a worker may only give up on an empty queue once the
        # stage before it has finished, otherwise the last utterance is lost.
        self._vad_done = threading.Event()
        self._stt_done = threading.Event()
        self._llm_done = threading.Event()
        self._health_done = threading.Event()
        self._first_audio_at: dict[int, float] = {}
        self._stt_done_at: dict[int, float] = {}
        self._segmenter: Any = None
        self._fatal: str | None = None
        self.cue = Cue(cfg.runtime.status_cue, notify=cfg.runtime.notify)
        self._ptt_socket: PttSocket | None = None
        self._ptt_stdin: StdinToggle | None = None
        self._ptt_key: KeyListener | None = None
        # Instant bypass: while held, capture blocks go straight to the player.
        self._bypass = threading.Event()
        self._bypass_frames = 0
        self._bypass_socket: PttSocket | None = None
        self._bypass_key: KeyListener | None = None
        self._profiler: ProfileWatcher | None = None

    # ------------------------------------------------------------------ #
    # Lifecycle
    # ------------------------------------------------------------------ #
    def prepare(self, *, load_llm: bool = True) -> Pipeline:
        """Load and warm every model before audio starts (avoids first-turn jank).

        Idempotent: `process_file` calls this too, so preparing an already
        warm pipeline must not reload and re-warm every stage (that costs
        seconds on CPU). A later call that asks for the LLM loads only the
        LLM that the first, lighter call skipped.
        """
        want_llm = load_llm and self.cfg.llm.enabled and self.cfg.runtime.mode != "passthrough"
        if self._prepared:
            if want_llm and not self._llm_prepared:
                self.rewriter.load()
                self.rewriter.warmup()
                self._llm_prepared = True
            return self
        t0 = time.perf_counter()
        cloud = getattr(self, "cloud", None)
        if cloud is not None:
            # The cloud owns STT/LLM/TTS; this process only captures, runs VAD
            # and plays the reply, so no model is loaded (or downloaded) here.
            log.info("cloud mode: forwarding turns to %s", cloud.url)
            self._prepared = True
            return self
        log.info("loading models...")
        route = getattr(self, "cloud_stages", None)
        cloud_stt = route is not None and self.cfg.cloud.route("stt", self.hardware_tier)
        cloud_llm = route is not None and self.cfg.cloud.route("llm", self.hardware_tier)
        cloud_tts = route is not None and self.cfg.cloud.route("tts", self.hardware_tier)
        if not cloud_stt:
            self.transcriber.load()
            self.transcriber.warmup()
            self._stt_local_ready = True
        if self.cfg.tts.enabled and self.cfg.tts.backend != "none" and not cloud_tts:
            self.synthesizer.load()
            self.synthesizer.warmup(profile=self.cfg.runtime.profile)
            self._tts_local_ready = True
        elif cloud_tts and self.cfg.cloud.fallback_local_tts:
            # Piper (or whichever local backend is configured) is the emergency
            # voice when the cloud TTS fails. Loading it must not defeat cloud-first.
            try:
                self.synthesizer.load()
                self._tts_local_ready = True
            except AIVoiceError as exc:
                log.warning("local TTS fallback unavailable: %s", exc)
        if want_llm and not cloud_llm:
            self.rewriter.load()
            self.rewriter.warmup()
            self._llm_local_ready = True
        self._llm_prepared = want_llm
        self.denoiser.warmup()
        self._prepared = True
        log.info("models ready in %.1f s", time.perf_counter() - t0)
        return self

    def start(self, *, capture: Any = None, player: Any = None) -> Pipeline:
        """Start the live path.

        ``capture``/``player`` replace the PortAudio objects, which is how the
        simulated microphone (and its stress harness) runs the exact same
        threads and queues on a machine without a sound card.
        """
        if self.cfg.runtime.mode == "passthrough":
            return self._start_passthrough(capture=capture, player=player)
        self.prepare()
        if self.cfg.runtime.ptt:
            self._segmenter = PttSegmenter(
                self.cfg.vad,
                self.cfg.audio.capture_rate,
                on_speech_start=self._on_speech_start,
            )
        else:
            self._segmenter = build_segmenter(
                self.cfg.vad, self.cfg.audio.capture_rate, on_speech_start=self._on_speech_start
            )
        warm = getattr(self._segmenter, "warmup", None)
        if callable(warm):
            warm()
        self.player = (
            player
            if player is not None
            else open_player(
                self.cfg.audio,
                samplerate=self.synthesizer.cfg.sample_rate,
                recovery=self._recovery,
            )
        )
        self._t0 = time.perf_counter()
        self.capture = self._open_capture(capture)
        for target, name in (
            (self._vad_worker, "aivoice-vad"),
            (self._stt_worker, "aivoice-stt"),
            (self._llm_worker, "aivoice-llm"),
            (self._tts_worker, "aivoice-tts"),
            (self._cue_worker, "aivoice-cue"),
            (self._health_worker, "aivoice-health"),
        ):
            th = threading.Thread(target=target, name=name, daemon=True)
            th.start()
            self._threads.append(th)
        self._start_ptt_sources()
        self._start_bypass_sources()
        if self.cfg.runtime.auto_profile:
            self._profiler = ProfileWatcher(
                self.cfg,
                interval=self.cfg.runtime.profile_interval_s,
                on_change=self._on_profile,
            ).start()
        self.cue.listening()
        log.info("pipeline running (mode=%s%s). Ctrl-C to stop.",
                 self.cfg.runtime.mode, ", push-to-talk" if self.cfg.runtime.ptt else "")
        return self

    def run_forever(self) -> None:
        try:
            while not self._stop.wait(0.25):
                if self._fatal:
                    raise StageError(self._fatal)
        except KeyboardInterrupt:
            log.info("interrupted")
        finally:
            self.stop()

    def stop(self) -> None:
        if getattr(self, "_stopped", False):
            return
        self._stopped = True
        if self._bypass.is_set():
            self.disable_bypass()
        for src in (
            self._ptt_socket,
            self._ptt_stdin,
            self._ptt_key,
            self._bypass_socket,
            self._bypass_key,
        ):
            if src is not None:
                try:
                    src.close()
                except Exception as exc:  # noqa: BLE001
                    log.debug("ptt source close failed: %s", exc)
        if self._profiler is not None:
            self._profiler.stop()
            self._profiler = None
        if self.capture is not None:
            self.capture.stop()
        # Only now may the workers wind down: the VAD drains what is queued,
        # flushes the in-progress utterance and passes the shutdown marker on.
        self._stop.set()
        for th in self._threads:
            th.join(timeout=10.0)
        self._threads.clear()
        if self.player is not None:
            self.player.close()
            self.player = None
        self.synthesizer.close()
        self.transcriber.close()
        self.cue.close()
        log.info("pipeline stopped")
        if self.metrics.names():
            print(self.metrics.table(), flush=True)

    # ------------------------------------------------------------------ #
    # Push-to-talk
    # ------------------------------------------------------------------ #
    def press(self) -> None:
        """Begin a PTT utterance (called by the socket/stdin/key source)."""
        if isinstance(self._segmenter, PttSegmenter):
            self._segmenter.press()

    def release(self) -> None:
        """End a PTT utterance and finalise it immediately."""
        if not isinstance(self._segmenter, PttSegmenter):
            return
        for seg in self._segmenter.release():
            self._enqueue_utterance(seg)

    def _start_bypass_sources(self) -> None:
        """Arm the instant-bypass hotkey and/or socket (raw mic pass-through)."""
        cfg = self.cfg.runtime
        if cfg.bypass_socket:
            try:
                self._bypass_socket = PttSocket(
                    cfg.bypass_socket,
                    self.enable_bypass,
                    self.disable_bypass,
                    label="bypass",
                ).start()
            except OSError as exc:
                log.warning("instant bypass socket unavailable: %s", exc)
        if cfg.bypass_key:
            try:
                self._bypass_key = KeyListener(
                    cfg.bypass_key, self.enable_bypass, self.disable_bypass
                ).start()
            except (RuntimeError, ValueError) as exc:
                log.warning("instant bypass key unavailable: %s", exc)
        if not cfg.bypass_socket and not cfg.bypass_key:
            log.info(
                "instant bypass: arm it with --bypass-key or --bypass-socket "
                "(hold = raw microphone, release = AI)"
            )

    def _start_ptt_sources(self) -> None:
        if not self.cfg.runtime.ptt:
            return
        started = False
        if self.cfg.runtime.ptt_socket:
            self._ptt_socket = PttSocket(
                self.cfg.runtime.ptt_socket, self.press, self.release
            ).start()
            started = True
        if self.cfg.runtime.ptt_stdin or not (self.cfg.runtime.ptt_socket or self.cfg.runtime.ptt_key):
            self._ptt_stdin = StdinToggle(self.press, self.release).start()
            started = True
        if self.cfg.runtime.ptt_key:
            try:
                self._ptt_key = KeyListener(
                    self.cfg.runtime.ptt_key, self.press, self.release
                ).start()
                started = True
            except (RuntimeError, ValueError) as exc:
                log.warning("global PTT key unavailable: %s", exc)
        if not started:
            log.warning(
                "push-to-talk is enabled but no trigger is configured; "
                "set runtime.ptt_socket, runtime.ptt_stdin or runtime.ptt_key"
            )

    # ------------------------------------------------------------------ #
    # Status cue / auto profile
    # ------------------------------------------------------------------ #
    def _cue_worker(self) -> None:
        while not self._stop.is_set():
            if self._stop.wait(0.1):
                return
            player = self.player
            if player is None:
                continue
            if (
                not player.playing
                and self._tts_q.empty()
                and self._llm_q.empty()
                and self._stt_q.empty()
            ):
                if isinstance(self._segmenter, PttSegmenter) and self._segmenter.active:
                    self.cue.listening()
                else:
                    self.cue.idle()

    def _check_health_once(self) -> None:
        """Single watchdog poll: recover unhealthy streams, set _fatal on exhaustion."""
        if self._stop.is_set():
            return
        capture = self.capture
        if capture is not None and not capture.is_healthy():
            log.warning("capture stream unhealthy; attempting recovery")
            self.metrics.counter("capture_recovery")
            try:
                capture.recover()
            except AudioRecoveryError as exc:
                self._fatal = str(exc)
                self.metrics.counter("capture_recovery_exhausted")
                log.error("capture recovery exhausted: %s", exc)
                return
        player = self.player
        if player is not None and not player.is_healthy():
            log.warning("playback stream unhealthy; attempting recovery")
            self.metrics.counter("playback_recovery")
            try:
                player.recover()
            except AudioRecoveryError as exc:
                self._fatal = str(exc)
                self.metrics.counter("playback_recovery_exhausted")
                log.error("playback recovery exhausted: %s", exc)
                return

    def _health_worker(self) -> None:
        """Watchdog: monitor capture/playback stream health and recover on failure.

        Polls every ``recovery.health_check_interval_s`` seconds. When a stream
        reports unhealthy (consecutive callback errors past the threshold) it
        calls :meth:`AudioCapture.recover` / :meth:`AudioPlayer.recover` to
        reopen the device transparently. If recovery is exhausted, sets
        ``self._fatal`` so ``run_forever`` surfaces a StageError and the
        operator can restart.
        """
        interval = self._recovery.health_check_interval_s
        try:
            while not self._stop.is_set():
                if self._stop.wait(interval):
                    return
                if self._fatal:
                    return
                self.governor.observe()
                self._check_health_once()
        finally:
            # Always observable, including the early returns above, so shutdown
            # can wait for the watchdog instead of guessing.
            self._health_done.set()

    def _denoise(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        """Denoise unless the governor dropped it to keep speech flowing."""
        governor = getattr(self, "governor", None)
        if governor is not None and governor.skip_denoise:
            return np.asarray(audio, dtype=np.float32)
        return self.denoiser.process(audio, sample_rate)

    def _apply_governor_level(self, level: int) -> None:
        """Apply a governor level: no LLM, then lean STT + no denoise."""
        self._governor_llm_off = level >= 1
        lean = level >= 2
        if lean and self._lean_beam is None:
            self._lean_beam = self.transcriber.cfg.beam_size
            self.transcriber.cfg.beam_size = 1
        elif not lean and self._lean_beam is not None:
            self.transcriber.cfg.beam_size = self._lean_beam
            self._lean_beam = None
        self.metrics.counter(f"governor_level_{level}")

    def _on_profile(self, name: str, window: str, applied: dict) -> None:
        log.info("auto profile -> %s (%s)", name, window or "no window")
        if "vad.min_silence_ms" in applied and self._segmenter is not None:
            self._segmenter.set_min_silence_ms(applied["vad.min_silence_ms"])
        if applied:
            log.info("profile overrides: %s", applied)

    # ------------------------------------------------------------------ #
    # Capture / VAD
    # ------------------------------------------------------------------ #
    def _open_capture(self, capture: Any = None) -> Any:
        """Open the simulated source if given, else the real input device."""
        if capture is not None:
            return capture.start()
        choice = resolve_input(self.cfg.audio)
        return AudioCapture(
            self.cfg.audio, self._on_frame, device=choice.index, recovery=self._recovery
        ).start()

    def feed_frame(self, frame: np.ndarray) -> None:
        """Push one capture block, as the PortAudio callback would."""
        self._on_frame(np.asarray(frame, dtype=np.float32))

    def _push_frame(self, frame: np.ndarray) -> None:
        """Append a capture block to the pre-allocated buffer (rarely grows)."""
        need = self._frame_fill + frame.size
        if need > self._frame_buf.size:
            grown = np.zeros(max(need, self._frame_buf.size * 2), dtype=np.float32)
            grown[: self._frame_fill] = self._frame_buf[: self._frame_fill]
            self._frame_buf = grown
        self._frame_buf[self._frame_fill : need] = frame
        self._frame_fill = need

    def _on_frame(self, frame: np.ndarray) -> None:
        if self._bypass.is_set():
            # Instant bypass: the raw microphone goes to the output right away.
            # A failed AI must not mean silence, and this path must not touch
            # the VAD/STT queues, so the release never transcribes old audio.
            self._bypass_frames += 1
            if self.player is not None:
                self.player.play(np.asarray(frame, dtype=np.float32), self.cfg.audio.capture_rate)
            return
        try:
            self._frame_q.put_nowait(frame)
        except queue.Full:
            # Capture outran the VAD. The oldest block is evicted, so this is
            # real dropped audio, not backpressure; surface it to metrics so a
            # benchmark can fail on it instead of guessing from timing.
            self.metrics.counter("frames_dropped")
            try:
                self._frame_q.get_nowait()
                self._frame_q.put_nowait(frame)
            except queue.Empty:
                self.metrics.counter("frames_dropped")

    def _on_speech_start(self) -> None:
        """Barge-in: user started talking over the AI."""
        self.cue.listening()
        if not self.cfg.runtime.barge_in:
            return
        log.info("barge-in: flushing playback")
        self._flush_playback("barge_in")

    def _flush_playback(self, reason: str) -> None:
        """Silence the current reply now without closing the output device.

        Queued LLM/TTS work belongs to the old generation; discard it so the
        stale sentence is never spoken after the interrupt or the bypass.
        """
        with self._gen_lock:
            self._gen += 1
        self.metrics.counter(reason)
        player = self.player
        if player is not None:
            flushed = getattr(player, "flush", None)
            if callable(flushed) and player.playing:
                self.metrics.counter("playback_flushed")
                flushed()
        for q in (self._tts_q, self._llm_q):
            while True:
                try:
                    q.get_nowait()
                except queue.Empty:
                    break

    # ------------------------------------------------------------------ #
    # Instant bypass
    # ------------------------------------------------------------------ #
    @property
    def bypass_active(self) -> bool:
        return self._bypass.is_set()

    def enable_bypass(self) -> None:
        """Send the raw microphone to the output while the AI is unavailable."""
        if self._bypass.is_set():
            return
        self._bypass.set()
        self._bypass_frames = 0
        log.warning("instant bypass: raw microphone -> output")
        self._flush_playback("bypass_engaged")
        self._drop_pending_capture()

    def disable_bypass(self) -> None:
        """Resume AI processing; audio captured while bypassed is not queued."""
        if not self._bypass.is_set():
            return
        self._bypass.clear()
        self.metrics.counter("bypass_released")
        self.metrics.record("bypass_frames", self._bypass_frames)
        log.info("instant bypass released after %d frames: AI resumed", self._bypass_frames)
        self._drop_pending_capture()

    def _drop_pending_capture(self) -> None:
        """Discard capture blocks and partial speech the bypass produced."""
        self._frame_fill = 0
        while True:
            try:
                self._frame_q.get_nowait()
            except queue.Empty:
                break
        reset = getattr(self._segmenter, "reset", None)
        if callable(reset):
            try:
                reset()
            except Exception:
                log.debug("segmenter reset failed", exc_info=True)

    def _vad_worker(self) -> None:
        assert self._segmenter is not None
        try:
            # Keep consuming after stop (the capture has already stopped, so the
            # queue only drains), then finalise whatever is still being spoken.
            while True:
                try:
                    frame = self._frame_q.get(timeout=0.2)
                except queue.Empty:
                    if self._stop.is_set():
                        break
                    continue
                self._push_frame(frame)
                while self._frame_fill >= FRAME:
                    # feed() copies what it keeps, so the view is safe here.
                    chunk = self._frame_buf[:FRAME]
                    for seg in self._segmenter.feed(chunk):
                        self._enqueue_utterance(seg)
                    remaining = self._frame_fill - FRAME
                    if remaining:
                        self._frame_buf[:remaining] = self._frame_buf[FRAME : self._frame_fill]
                    self._frame_fill = remaining
            for seg in self._segmenter.flush():
                self._enqueue_utterance(seg)
        finally:
            # Everything above is queued ahead of this marker, so STT drains it
            # before shutting down instead of dropping the tail of the call.
            self._stt_q.put(_END)
            self._vad_done.set()

    def _enqueue_utterance(self, seg: SpeechSegment) -> None:
        if seg.audio.size == 0:
            return
        self._next_id += 1
        with self._gen_lock:
            gen = self._gen
        item = Utterance(
            id=self._next_id,
            audio=seg.audio,
            sample_rate=seg.sample_rate,
            # Measure from the last speech sample; the endpointing window after
            # it is time the user already spent waiting, not pipeline latency.
            end_ts=self._t0 + (seg.speech_end_s if seg.speech_end_s is not None else seg.end_s),
            generation=gen,
        )
        try:
            self._stt_q.put_nowait(item)
            self.metrics.counter("utterances_enqueued")
            self.cue.processing("transcribing")
        except queue.Full:
            try:
                self._stt_q.get_nowait()
                self._stt_q.put_nowait(item)
                self.metrics.counter("utterances_enqueued")
                self.metrics.counter("utterances_dropped")
            except queue.Empty:
                self.metrics.counter("utterances_dropped")

    # ------------------------------------------------------------------ #
    # STT
    # ------------------------------------------------------------------ #
    def _stt_worker(self) -> None:
        while True:
            try:
                item = self._stt_q.get(timeout=0.5)
            except queue.Empty:
                if self._stop.is_set() and self._vad_done.is_set():
                    break
                continue
            if item is _END:
                break
            if self._is_stale(item.generation):
                log.debug("dropping stale utterance %d", item.id)
                continue
            if getattr(self, "cloud", None) is not None:
                self._cloud_turn(item)
                continue
            try:
                with self.metrics.timer("denoise_ms"):
                    clean = self._denoise(item.audio, item.sample_rate)
                route = getattr(self, "cloud_stages", None)
                tr = None
                if route is not None and self.cfg.cloud.route("stt", self.hardware_tier):
                    try:
                        with self.metrics.timer("cloud_stt_ms"):
                            cloud_tr = route.stt(clean, item.sample_rate)
                        tr = Transcript(
                            text=cloud_tr.text,
                            language=cloud_tr.language,
                            language_prob=cloud_tr.confidence,
                            duration_s=len(clean) / max(1, item.sample_rate),
                            latency_ms=0.0,
                            segments=1,
                        )
                        self.metrics.counter("cloud_stt_ok")
                    except CloudError as exc:
                        self.metrics.counter("cloud_stt_failed")
                        log.warning(
                            "[%d] cloud STT failed (%s); falling back locally",
                            item.id,
                            exc,
                        )
                if tr is None:
                    with self.metrics.timer("stt_ms"):
                        tr = self.transcriber.transcribe(clean, item.sample_rate)
                self.metrics.record("stt_rtf", tr.latency_ms / max(1.0, tr.duration_s * 1000))
                self.metrics.record("stt_confidence", tr.confidence * 100)
                if tr.confidence < 0.3 and tr.text.strip():
                    self.metrics.counter("stt_low_confidence")
                    log.info("[%d] low-confidence transcript (conf=%.2f): %r", item.id, tr.confidence, tr.text[:60])
                # Speech end -> transcript ready, the part of the turn a caller
                # waits through before any synthesis can start.
                stt_done = time.perf_counter()
                self.metrics.record("stt_end_to_done_ms", (stt_done - item.end_ts) * 1000)
                self._stt_done_at[item.id] = stt_done
                if len(self._stt_done_at) > 200:
                    self._stt_done_at.pop(next(iter(self._stt_done_at)))
                if not tr.text.strip():
                    log.info("[%d] (no speech recognised)", item.id)
                    self.metrics.counter("empty_transcript")
                    continue
                corrected, fixes = self.glossary.correct_transcript(tr.text)
                if fixes:
                    log.info("[%d] glossary fixes: %s", item.id, ", ".join(f"{c.original}->{c.corrected}" for c in fixes))
                self._log_transcript(item.id, tr.text, corrected, tr.language)
                self.metrics.counter("utterances_transcribed")
                if self.cfg.runtime.save_wav_dir:
                    d = self.cfg.resolve(self.cfg.runtime.save_wav_dir)
                    write_wav(d / f"utt_{item.id:04d}_in.wav", clean, item.sample_rate)
                if self._is_stale(item.generation):
                    log.debug("dropping utterance %d superseded during STT", item.id)
                    continue
                job = TextJob(item.id, corrected, item.generation, item.end_ts)
                self.cue.processing("thinking")
                try:
                    self._llm_q.put_nowait(job)
                except queue.Full:
                    log.warning("LLM queue full; dropping utterance %d", item.id)
                    self.metrics.counter("llm_queue_full")
                    self.metrics.counter("utterances_dropped")
            except ModelMissingError as exc:
                self._fatal = str(exc)
                self.metrics.counter("stt_fatal")
                log.error("%s", exc)
                break
            except AIVoiceError as exc:
                self.metrics.counter("stt_failed")
                log.error("STT stage failed: %s", exc)
            except Exception:
                self.metrics.counter("stt_failed")
                log.exception("unexpected STT failure")
        self._llm_q.put(_END)
        self._stt_done.set()

    # ------------------------------------------------------------------ #
    # LLM
    # ------------------------------------------------------------------ #
    def _llm_worker(self) -> None:
        while True:
            try:
                job = self._llm_q.get(timeout=0.5)
            except queue.Empty:
                if self._stop.is_set() and self._stt_done.is_set():
                    break
                continue
            if job is _END:
                break
            if self._is_stale(job.generation):
                continue
            try:
                self._process_text(job)
            except AIVoiceError as exc:
                self.metrics.counter("llm_failed")
                log.error("LLM stage failed: %s", exc)
                self._emit(job, job.text, source="fallback")
            except Exception:
                self.metrics.counter("llm_failed")
                log.exception("unexpected LLM failure")
                self._emit(job, job.text, source="fallback")
        self._tts_q.put(_END)
        self._llm_done.set()

    def _process_text(self, job: TextJob) -> None:
        fs = self.cfg.llm.fast_skip
        with self.metrics.timer("guard_ms"):
            decision = decide(
                job.text,
                min_words_for_llm=fs.min_words_for_llm,
                drop_fillers=fs.drop_fillers,
                skip_if_grammatical=fs.skip_if_grammatical,
                force_rewrite=self.cfg.runtime.mode == "translate",
            ) if fs.enabled else None
        if decision is not None:
            self.metrics.record("guard_us", decision.elapsed_ms * 1000)
            if decision.action is Action.DROP:
                log.info("[%d] dropped (%s)", job.id, decision.reason)
                return
            if decision.action is Action.SKIP_LLM:
                self.metrics.counter("llm_skipped")
                log.info("[%d] fast-skip LLM (%s): %r", job.id, decision.reason, decision.text[:90])
                self._emit_chunks(job, decision.text, source="skip")
                return
        if not self.cfg.llm.enabled or self.cfg.runtime.mode == "passthrough":
            self._emit_chunks(job, job.text, source="skip")
            return
        if getattr(self, "_governor_llm_off", False):
            # Adaptive quality: the words still come out, uncorrected.
            self.metrics.counter("governor_llm_off")
            self._emit_chunks(job, job.text, source="skip")
            return

        mode = "translate" if self.cfg.runtime.mode == "translate" else "rewrite"
        route = getattr(self, "cloud_stages", None)
        if route is not None and self.cfg.cloud.route("llm", self.hardware_tier):
            try:
                with self.metrics.timer("cloud_llm_ms"):
                    cloud_llm = route.llm(job.text, mode=mode)
            except CloudError as exc:
                self.metrics.counter("cloud_llm_failed")
                log.warning("[%d] cloud LLM failed (%s)", job.id, exc)
                if not getattr(self, "_llm_local_ready", False):
                    self._emit_chunks(job, job.text, source="fallback")
                    return
            else:
                out = cloud_llm.text.strip()
                if not out or (
                    mode == "rewrite" and not rewrite_preserves_content(job.text, out)
                ):
                    self.metrics.counter("cloud_llm_rejected")
                    log.warning("[%d] cloud LLM output rejected; speaking transcript", job.id)
                    self._emit_chunks(job, job.text, source="fallback")
                    return
                self.metrics.counter("cloud_llm_ok")
                self._emit_chunks(job, out, source="llm")
                return
        masked = self.glossary.protect(job.text)
        has_masks = bool(masked.mapping or masked.patterns)
        t0 = time.perf_counter()
        first_token_at: float | None = None
        chunks: list[str] = []
        emitted_any = False

        chunker = SentenceChunker(
            min_chars=18,
            max_chars=min(110, self.cfg.tts.max_chars),
            hard_max=min(180, self.cfg.tts.max_chars + 40),
            first_min_chars=self.cfg.tts.first_chunk_min_chars,
        )

        def on_piece(piece: str) -> None:
            nonlocal first_token_at, emitted_any
            if first_token_at is None:
                first_token_at = time.perf_counter()
                self.metrics.record("llm_first_token_ms", (first_token_at - t0) * 1000)
            for chunk in chunker.feed(piece):
                chunks.append(chunk)
                if not has_masks and mode != "rewrite":
                    emitted_any = True
                    self._emit(job, chunk, source="llm")

        if has_masks:
            # Correctness over latency: validate the whole rewrite before speaking
            # so a dropped name/price can fall back to the transcript.
            try:
                raw = self.rewriter.rewrite(
                    masked.text, mode=mode, should_stop=lambda: self._is_stale(job.generation)
                )
            except AIVoiceError as exc:
                self.metrics.counter("llm_failed")
                log.warning("[%d] LLM unavailable (%s); speaking the transcript", job.id, exc)
                self._emit_chunks(job, job.text, source="fallback")
                return
            final = self.glossary.apply_llm_output(job.text, raw, masked)
            safe_chunker = SentenceChunker(
                min_chars=18, max_chars=min(110, self.cfg.tts.max_chars),
                first_min_chars=self.cfg.tts.first_chunk_min_chars,
            )
            for chunk in safe_chunker.feed(final) + safe_chunker.flush():
                self._emit(job, chunk, source="llm")
        elif mode == "rewrite":
            # Gated streaming. A rewrite must be proven faithful before a single
            # word of it is spoken, but waiting for the last token gives up the
            # latency win of streaming. Coverage is monotone in the output, so
            # the first partial that passes is a proof the final cannot fail:
            # audio starts there and the decision is never revisited. Tokens
            # that do not reach the threshold stay held, and a rewrite that
            # finishes short is replaced by the transcript before any audio goes
            # out - so spoken text and the transcript can never disagree.
            held: list[str] = []
            pieces: list[str] = []
            released = False

            def speak(chunk: str, source: str = "llm") -> None:
                nonlocal emitted_any
                emitted_any = True
                chunks.append(chunk)
                self._emit(job, chunk, source=source)

            def release_held() -> None:
                nonlocal released
                released = True
                gate_ms = (time.perf_counter() - (first_token_at or t0)) * 1000
                self.metrics.record("llm_gate_wait_ms", gate_ms)
                self.metrics.counter("llm_gate_released_early")
                for chunk in chunker.feed("".join(held)):
                    speak(chunk)

            failed: AIVoiceError | None = None
            try:
                for piece in self.rewriter.stream(
                    masked.text, mode=mode, should_stop=lambda: self._is_stale(job.generation)
                ):
                    if first_token_at is None:
                        first_token_at = time.perf_counter()
                        self.metrics.record("llm_first_token_ms", (first_token_at - t0) * 1000)
                    pieces.append(piece)
                    if released:
                        for chunk in chunker.feed(piece):
                            speak(chunk)
                    else:
                        held.append(piece)
                        partial = _trim_runaway(clean_llm_text("".join(held)), job.text)
                        if partial_rewrite_is_viable(job.text, partial):
                            release_held()
                    if self._is_stale(job.generation):
                        break
            except AIVoiceError as exc:
                # A missing or crashed LLM must not drop the turn. Nothing was
                # spoken before validation, so the transcript can still go out.
                failed = exc
                self.metrics.counter("llm_failed")
                log.warning("[%d] LLM unavailable (%s); speaking the transcript", job.id, exc)

            candidate = _trim_runaway(clean_llm_text("".join(pieces)), job.text)
            if failed is not None and not released:
                final = job.text
                for chunk in chunker.feed(final) + chunker.flush():
                    speak(chunk, source="fallback")
            elif released:
                for chunk in chunker.flush():
                    speak(chunk)
                final = candidate or job.text
            else:
                safe_chunker = SentenceChunker(
                    min_chars=18,
                    max_chars=min(110, self.cfg.tts.max_chars),
                    first_min_chars=self.cfg.tts.first_chunk_min_chars,
                )
                accepted = bool(candidate) and rewrite_preserves_content(job.text, candidate)
                if not accepted and candidate:
                    self.metrics.counter("llm_rewrite_rejected")
                    log.warning("[%d] using transcript after low-retention rewrite", job.id)
                final = candidate if accepted else job.text
                for chunk in safe_chunker.feed(final) + safe_chunker.flush():
                    speak(chunk, source="llm" if accepted else "fallback")
        else:
            try:
                for piece in self.rewriter.stream(
                    masked.text, mode=mode, should_stop=lambda: self._is_stale(job.generation)
                ):
                    on_piece(piece)
                    if self._is_stale(job.generation):
                        break
            except AIVoiceError as exc:
                self.metrics.counter("llm_failed")
                log.warning("[%d] LLM unavailable (%s); speaking the transcript", job.id, exc)
                if not emitted_any and not self._is_stale(job.generation):
                    self._emit_chunks(job, job.text, source="fallback")
                return
            tail = chunker.flush()
            for chunk in tail:
                emitted_any = True
                self._emit(job, chunk, source="llm")
            final = clean_llm_text(" ".join([*chunks, *tail])) or job.text
            if not emitted_any and not self._is_stale(job.generation):
                self._emit(job, job.text, source="fallback")
        self.metrics.record("llm_ms", (time.perf_counter() - t0) * 1000)
        if self.cfg.runtime.print_transcript:
            print(f"  -> {final}", flush=True)
        if self.cfg.runtime.save_wav_dir:
            d = self.cfg.resolve(self.cfg.runtime.save_wav_dir)
            d.mkdir(parents=True, exist_ok=True)
            (d / f"utt_{job.id:04d}.txt").write_text(
                json.dumps({"in": job.text, "out": final, "mode": mode}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

    def _emit_chunks(self, job: TextJob, text: str, *, source: str) -> None:
        """Speak the first completed clause while later ones are still queued.

        Without this, a long transcript was synthesized as one blob: Piper had
        to wait for the whole text before the first sample existed. Clause-sized
        jobs let the TTS worker start on clause 1 immediately.
        """
        chunker = SentenceChunker(
            min_chars=18,
            max_chars=min(110, self.cfg.tts.max_chars),
            first_min_chars=self.cfg.tts.first_chunk_min_chars,
        )
        chunks = chunker.feed(text) + chunker.flush()
        if not chunks:
            return
        for chunk in chunks:
            self._emit(job, chunk, source=source)

    def _emit(self, job: TextJob, text: str, *, source: str) -> None:
        text = (text or "").strip()
        if not text or self._is_stale(job.generation):
            return
        try:
            self._tts_q.put_nowait(TextJob(job.id, text, job.generation, job.end_ts, source))
        except queue.Full:
            self.metrics.counter("tts_queue_full")
            log.warning("TTS queue full; dropping clause")

    # ------------------------------------------------------------------ #
    # TTS
    # ------------------------------------------------------------------ #
    def _tts_worker(self) -> None:
        while True:
            try:
                job = self._tts_q.get(timeout=0.5)
            except queue.Empty:
                if self._stop.is_set() and self._llm_done.is_set():
                    break
                continue
            if job is _END:
                break
            if self._is_stale(job.generation):
                continue
            try:
                t0 = time.perf_counter()
                route = getattr(self, "cloud_stages", None)
                audio: np.ndarray | None = None
                sr = 0
                if route is not None and self.cfg.cloud.route("tts", self.hardware_tier):
                    try:
                        with self.metrics.timer("cloud_tts_ms"):
                            cloud_tts = route.tts(job.text)
                        audio, sr = cloud_tts.audio, cloud_tts.sample_rate
                        self.metrics.counter("cloud_tts_ok")
                    except CloudError as exc:
                        self.metrics.counter("cloud_tts_failed")
                        log.warning("cloud TTS failed (%s); using local fallback", exc)
                if audio is None:
                    audio, sr = self.synthesizer.synthesize(
                        job.text, profile=self.cfg.runtime.profile
                    )
                if audio.size == 0 or self._is_stale(job.generation):
                    continue
                is_first_clause = job.id not in self._first_audio_at
                if is_first_clause:
                    self._first_audio_at[job.id] = time.perf_counter()
                    self.metrics.record(
                        "e2e_first_audio_ms", (self._first_audio_at[job.id] - job.end_ts) * 1000
                    )
                    # Split the turn so a regression can be attributed: STT done
                    # -> first synthesized sample, and sample -> submitted to the
                    # output device.
                    stt_done = self._stt_done_at.get(job.id)
                    if stt_done is not None:
                        self.metrics.record(
                            "stt_done_to_first_audio_ms",
                            (self._first_audio_at[job.id] - stt_done) * 1000,
                        )
                    if len(self._first_audio_at) > 200:
                        for old in sorted(self._first_audio_at)[:-100]:
                            self._first_audio_at.pop(old, None)
                self.metrics.record("tts_ms", (time.perf_counter() - t0) * 1000)
                self.metrics.record("tts_audio_s", audio.size / sr)
                assert self.player is not None
                self.player.play(audio, sr)
                if is_first_clause:
                    # One sample per utterance: this is the submit cost of the
                    # first clause only, not of every clause in the turn.
                    self.metrics.record(
                        "first_audio_to_submit_ms",
                        (time.perf_counter() - self._first_audio_at[job.id]) * 1000,
                    )
                self.cue.speaking()
                log.debug("[%d] spoke %r", job.id, job.text[:60])
            except AIVoiceError as exc:
                self.metrics.counter("tts_failed")
                log.error("TTS failed: %s", exc)
            except Exception:
                self.metrics.counter("tts_failed")
                log.exception("unexpected TTS failure")

    # ------------------------------------------------------------------ #
    # Passthrough mode
    # ------------------------------------------------------------------ #
    def _start_passthrough(self, *, capture: Any = None, player: Any = None) -> Pipeline:
        log.info("passthrough mode: denoise only, no STT/LLM/TTS")
        self.player = (
            player
            if player is not None
            else open_player(self.cfg.audio, samplerate=48000)
        )

        def on_frame(frame: np.ndarray) -> None:
            if self.player is None:
                return
            self.player.play(frame, self.cfg.audio.capture_rate)

        if capture is not None:
            # A simulated source is already paced; route its blocks to the player.
            capture.on_frame = on_frame
            self.capture = capture.start()
        else:
            self.capture = AudioCapture(
                self.cfg.audio,
                on_frame,
                device=resolve_input(self.cfg.audio).index,
                recovery=self._recovery,
            ).start()
        # A passthrough call still loses its device mid-call (USB unplug,
        # Bluetooth dropout), so the same watchdog recovers capture and playback.
        if self._recovery.enabled:
            th = threading.Thread(
                target=self._health_worker, name="aivoice-health", daemon=True
            )
            th.start()
            self._threads.append(th)
        return self

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #
    def _is_stale(self, gen: int) -> bool:
        with self._gen_lock:
            return gen != self._gen

    def _log_transcript(self, uid: int, raw: str, corrected: str, lang: str) -> None:
        if not self.cfg.runtime.print_transcript:
            return
        if corrected != raw:
            print(f"[{uid}] {lang}: {raw}", flush=True)
            print(f"      corrected: {corrected}", flush=True)
        else:
            print(f"[{uid}] {lang}: {corrected}", flush=True)

    # ------------------------------------------------------------------ #
    # Offline processing (no audio hardware required)
    # ------------------------------------------------------------------ #
    def process_file(
        self,
        input_path: str | Path,
        output_path: str | Path,
        *,
        use_vad: bool = True,
        language: str | None = None,
    ) -> FileResult:
        self.prepare()
        if getattr(self, "cloud", None) is not None:
            return self._process_file_cloud(
                input_path, output_path, language=language
            )
        started = time.perf_counter()
        audio, sr = read_wav(input_path, target_rate=16000)
        result = FileResult()
        if use_vad:
            seg = build_segmenter(self.cfg.vad, sr)
            segments: list[SpeechSegment] = []
            for i in range(0, len(audio), FRAME):
                segments.extend(seg.feed(audio[i : i + FRAME]))
            segments.extend(seg.flush())
            if not segments:
                log.warning("VAD found no speech; processing the whole file")
                segments = [SpeechSegment(audio, 0.0, len(audio) / sr, sr)]
        else:
            segments = [SpeechSegment(audio, 0.0, len(audio) / sr, sr)]
        result.segments = len(segments)
        rendered: list[np.ndarray] = []
        out_sr = self.cfg.tts.sample_rate

        for idx, s in enumerate(segments):
            t_start = time.perf_counter()
            clean = self._denoise(s.audio, s.sample_rate)
            tr = self.transcriber.transcribe(clean, s.sample_rate, language=language)
            result.transcript += (" " if result.transcript else "") + tr.text
            result.language = tr.language
            corrected, _fixes = self.glossary.correct_transcript(tr.text)
            result.corrected = corrected
            decision = decide(
                corrected,
                min_words_for_llm=self.cfg.llm.fast_skip.min_words_for_llm,
                drop_fillers=self.cfg.llm.fast_skip.drop_fillers,
                skip_if_grammatical=self.cfg.llm.fast_skip.skip_if_grammatical,
                force_rewrite=self.cfg.runtime.mode == "translate",
            )
            result.action, result.reason = decision.action.value, decision.reason
            if decision.action is Action.DROP:
                continue
            final = corrected
            if (
                decision.action is Action.REWRITE
                and self.cfg.llm.enabled
                and not getattr(self, "_governor_llm_off", False)
            ):
                masked = self.glossary.protect(corrected)
                mode = "translate" if self.cfg.runtime.mode == "translate" else "rewrite"
                try:
                    raw = self.rewriter.rewrite(masked.text, mode=mode)
                    final = self.glossary.apply_llm_output(corrected, raw, masked)
                except AIVoiceError as exc:
                    # The turn must go through: a missing or crashed LLM leaves
                    # the corrected transcript as the spoken text, and the
                    # report names why instead of dropping the utterance.
                    log.warning("LLM unavailable (%s); speaking the transcript", exc)
                    self.metrics.counter("llm_failed")
                    result.reason = f"llm-unavailable: {exc}"
                    final = corrected
            if decision.action is Action.REWRITE and getattr(self, "_governor_llm_off", False):
                result.reason = "governor: llm off"
                self.metrics.counter("governor_llm_off")
            result.output_text += (" " if result.output_text else "") + final
            chunks = SentenceChunker(
                min_chars=18, max_chars=min(110, self.cfg.tts.max_chars)
            )
            pieces = chunks.feed(final) + chunks.flush()
            for piece in pieces:
                a, asr = self.synthesizer.synthesize(
                    piece, profile=self.cfg.runtime.profile
                )
                if a.size:
                    rendered.append(a)
                    out_sr = asr
                    if "first_audio_ms" not in result.timings:
                        # Speech end -> first synthesised sample, measured
                        # inside the same call, not summed from stage timers.
                        result.timings["first_audio_ms"] = (time.perf_counter() - started) * 1000
            result.timings[f"utterance_{idx}_ms"] = (time.perf_counter() - t_start) * 1000
            observer = getattr(self, "governor", None)
            if observer is not None:
                observer.observe(latency_ms=result.timings.get("first_audio_ms"))

        if rendered:
            gap = np.zeros(int(0.06 * out_sr), dtype=np.float32)
            merged: list[np.ndarray] = []
            for a in rendered:
                merged.extend([a, gap])
            write_wav(output_path, np.concatenate(merged), out_sr)
            result.output_wav = str(output_path)
        else:
            write_wav(output_path, np.zeros(0, dtype=np.float32), out_sr)
            result.output_wav = str(output_path)
        result.timings["total_ms"] = (time.perf_counter() - started) * 1000
        return result

    def _cloud_turn(self, item: Utterance) -> None:
        """Forward one utterance to the cloud and play its reply."""
        started = time.perf_counter()
        cloud = getattr(self, "cloud", None)
        if cloud is None:
            return
        try:
            reply = cloud.turn(item.audio, item.sample_rate)
        except CloudError as exc:
            # A failed turn is reported; the raw microphone is still there for
            # the operator (or the instant bypass), so this is not a crash.
            log.warning("[%d] cloud turn failed: %s", item.id, exc)
            self.metrics.counter("cloud_failed")
            return
        self.metrics.record("cloud_turn_ms", (time.perf_counter() - started) * 1000)
        self.metrics.counter("cloud_turns")
        if reply.text.strip():
            self._log_transcript(item.id, reply.text, reply.text, self.cfg.runtime.mode)
        if not reply.audio.size:
            return
        player = self.player
        if player is None or self._is_stale(item.generation):
            return
        with self._gen_lock:
            if item.generation != self._gen:
                return
            player.play(np.asarray(reply.audio, dtype=np.float32), reply.sample_rate)

    def _process_file_cloud(
        self, input_path: str | Path, output_path: str | Path, *, language: str | None
    ) -> FileResult:
        """File mode in the cloud: one request for the whole file (no local VAD).

        The live path segments locally so replies start early; a file has no
        such deadline, so the cloud does its own VAD and one round trip keeps
        the protocol simple (the server reports how many turns it used).
        """
        started = time.perf_counter()
        audio, sr = read_wav(input_path, target_rate=16000)
        result = FileResult()
        cloud = getattr(self, "cloud", None)
        if cloud is None:
            return result
        try:
            reply = cloud.turn(audio, sr, language=language)
        except CloudError as exc:
            raise AIVoiceError(f"cloud turn failed: {exc}") from exc
        out = reply.audio if reply.audio.size else np.zeros(0, dtype=np.float32)
        write_wav(output_path, out, reply.sample_rate)
        result.output_wav = str(output_path)
        result.output_text = reply.text
        result.reason = reply.reason
        result.language = language or ""
        result.timings = dict(reply.timings)
        result.timings["total_ms"] = (time.perf_counter() - started) * 1000
        result.segments = int(result.timings.get("segments", 1))
        return result

    def say(self, text: str, *, output_wav: str | Path | None = None) -> None:
        """Speak text into the virtual mic (or a WAV). Used by `aivoice say`."""
        self.synthesizer.load()
        self.synthesizer.warmup(profile=self.cfg.runtime.profile)
        player = open_player(self.cfg.audio, wav_path=output_wav, samplerate=self.cfg.tts.sample_rate)
        try:
            for audio, sr in self.synthesizer.synthesize_chunks(
                text, profile=self.cfg.runtime.profile
            ):
                player.play(audio, sr)
            player.wait_until_idle(timeout=max(5.0, len(text) / 8))
        finally:
            player.close()


__all__ = ["FRAME", "FileResult", "Pipeline", "TextJob", "Utterance"]
