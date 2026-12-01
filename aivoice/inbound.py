"""Inbound fast path: translate the other person's voice into your headphones.

Captures the monitor of the default sink (what you hear), transcribes it,
optionally translates it, and speaks it to your headphones. Denoising and the
grammar rewriter are off by default: reaction speed matters more than polish.

The TTS engine is the same Kokoro model, so this path is CPU-bound. Use a
headphone sink that is *different* from the sink being monitored, otherwise the
translation is captured again and loops.
"""

from __future__ import annotations

import dataclasses
import logging
import queue
import shutil
import subprocess
import threading
import time

import numpy as np

from .audio.io import AudioCapture, AudioPlayer, resolve_input, resolve_output
from .audio.vad import SpeechSegment, VadSegmenter
from .config import Config
from .cue import Cue
from .errors import AIVoiceError, AudioDeviceError, StageError
from .metrics import Metrics
from .stages.denoise import build_denoiser
from .stages.llm import Rewriter
from .stages.stt import Transcriber
from .stages.tts import Synthesizer
from .text.chunker import split_text

log = logging.getLogger(__name__)

FRAME = 512

_LANG_NAMES = {
    "en": "english", "ur": "urdu", "hi": "hindi", "es": "spanish", "fr": "french",
    "de": "german", "it": "italian", "pt": "portuguese", "ja": "japanese",
    "zh": "chinese", "ar": "arabic", "ru": "russian", "tr": "turkish",
}


def default_monitor() -> str | None:
    """Name of the monitor source for the current default sink."""
    if not shutil.which("pactl"):
        return None
    try:
        out = subprocess.run(
            ["pactl", "get-default-sink"], check=False, capture_output=True, text=True, timeout=3
        )
    except (OSError, subprocess.SubprocessError):
        return None
    sink = out.stdout.strip().splitlines()[0] if out.returncode == 0 and out.stdout.strip() else ""
    return f"{sink}.monitor" if sink else None


def _same_language(code: str | None, target: str) -> bool:
    if not code:
        return False
    target_l = target.strip().lower()
    return target_l == code.lower() or target_l == _LANG_NAMES.get(code.lower())


class InboundPipeline:
    def __init__(self, cfg: Config, *, metrics: Metrics | None = None) -> None:
        self.cfg = cfg
        self.metrics = metrics or Metrics(cfg.resolve(cfg.runtime.metrics_jsonl))
        self.transcriber = Transcriber(cfg.stt)
        self.rewriter = Rewriter(cfg.llm)
        self.synthesizer = Synthesizer(cfg.tts)
        self.denoiser = build_denoiser(cfg.denoise)
        self.cue = Cue(cfg.runtime.status_cue, notify=cfg.runtime.notify)
        self.capture: AudioCapture | None = None
        self.player: AudioPlayer | None = None
        self._q: queue.Queue[np.ndarray] = queue.Queue(maxsize=256)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._segmenter: VadSegmenter | None = None
        self._fatal: str | None = None

    # ------------------------------------------------------------------ #
    def prepare(self) -> InboundPipeline:
        t0 = time.perf_counter()
        log.info("loading inbound models...")
        self.transcriber.load()
        self.transcriber.warmup()
        if self.cfg.inbound.translate and self.cfg.llm.enabled:
            self.rewriter.load()
            self.rewriter.warmup()
        if self.cfg.tts.enabled and self.cfg.tts.backend != "none":
            self.synthesizer.load()
            self.synthesizer.warmup(profile=self.cfg.runtime.profile)
        log.info("inbound models ready in %.1f s", time.perf_counter() - t0)
        return self

    def start(self) -> InboundPipeline:
        self.prepare()
        source = self.cfg.inbound.input_device or default_monitor()
        if not source:
            raise AudioDeviceError(
                "no monitor source found",
                hint="set inbound.input_device to a source name (see `aivoice devices`)",
            )
        icfg = dataclasses.replace(self.cfg.audio, input_device=source)
        choice = resolve_input(icfg)

        out_sr = self.synthesizer.cfg.sample_rate
        if self.cfg.inbound.output_device:
            ocfg = dataclasses.replace(
                self.cfg.audio,
                output_device=self.cfg.inbound.output_device,
                output_volume=self.cfg.inbound.volume,
                allow_default_output_fallback=False,
            )
            ochoice = resolve_output(ocfg)
            self.player = AudioPlayer(ocfg, device=ochoice.index).start(out_sr)
            log.info("inbound playback: %s", ochoice.label)
        else:
            ocfg = dataclasses.replace(self.cfg.audio, output_volume=self.cfg.inbound.volume)
            self.player = AudioPlayer(ocfg, device=None).start(out_sr)
            log.info("inbound playback: system default output")

        vad_cfg = dataclasses.replace(self.cfg.vad, min_silence_ms=self.cfg.inbound.min_silence_ms)
        self._segmenter = VadSegmenter(vad_cfg, self.cfg.audio.capture_rate)
        self.capture = AudioCapture(icfg, self._on_frame, device=choice.index).start()
        self._thread = threading.Thread(target=self._run, name="aivoice-inbound", daemon=True)
        self._thread.start()
        log.info("inbound loop running: %s -> %s", source, self.cfg.inbound.target_language)
        return self

    def _on_frame(self, frame: np.ndarray) -> None:
        try:
            self._q.put_nowait(frame)
        except queue.Full:
            try:
                self._q.get_nowait()
                self._q.put_nowait(frame)
            except queue.Empty:
                pass

    def _run(self) -> None:
        assert self._segmenter is not None
        buf = np.zeros(0, dtype=np.float32)
        while not self._stop.is_set():
            try:
                frame = self._q.get(timeout=0.2)
            except queue.Empty:
                continue
            buf = np.concatenate([buf, frame])
            while buf.size >= FRAME:
                chunk, buf = buf[:FRAME], buf[FRAME:]
                for seg in self._segmenter.feed(chunk):
                    self._process(seg)
        for seg in self._segmenter.flush():
            self._process(seg)

    # ------------------------------------------------------------------ #
    def _process(self, seg: SpeechSegment) -> None:
        if self._stop.is_set() or seg.audio.size == 0:
            return
        try:
            self.cue.processing("transcribing inbound")
            audio = seg.audio
            if self.cfg.inbound.denoise:
                audio = self.denoiser.process(audio, seg.sample_rate)
            t0 = time.perf_counter()
            tr = self.transcriber.transcribe(
                audio, seg.sample_rate, language=self.cfg.inbound.stt_language
            )
            self.metrics.record("inbound_stt_ms", (time.perf_counter() - t0) * 1000)
            text = tr.text.strip()
            if not text:
                self.cue.idle()
                return
            log.info("inbound [%s]: %s", tr.language, text)

            out = text
            target = self.cfg.inbound.target_language
            # Resolve language codes ("es") to names ("Spanish") for the LLM
            # prompt, which expects a language name.
            target_name = _LANG_NAMES.get(target.strip().lower(), target.strip())
            if self.cfg.inbound.translate and self.cfg.llm.enabled and not _same_language(
                tr.language, target
            ):
                self.cue.processing(f"translating -> {target_name}")
                t0 = time.perf_counter()
                out = self.rewriter.rewrite(text, mode="translate", target_language=target_name)
                self.metrics.record("inbound_llm_ms", (time.perf_counter() - t0) * 1000)
                out = out or text

            chunks = split_text(
                out,
                min_chars=12,
                max_chars=self.cfg.inbound.max_chars,
                hard_max=self.cfg.inbound.max_chars + 40,
            ) or [out]
            self.cue.speaking()
            for chunk in chunks:
                if self._stop.is_set():
                    break
                t0 = time.perf_counter()
                audio_out, sr = self.synthesizer.synthesize(
                    chunk, profile=self.cfg.runtime.profile
                )
                self.metrics.record("inbound_tts_ms", (time.perf_counter() - t0) * 1000)
                if audio_out.size:
                    assert self.player is not None
                    self.player.play(audio_out, sr)
            if self.player is not None:
                self.player.wait_until_idle(timeout=30.0)
            self.cue.idle()
        except AIVoiceError as exc:
            log.error("inbound stage failed: %s", exc)
            self.cue.error(str(exc)[:60])
        except Exception:
            log.exception("unexpected inbound failure")
            self.cue.error("inbound failure")

    def run_forever(self) -> None:
        try:
            while not self._stop.wait(0.25):
                if self._fatal:
                    raise StageError(self._fatal)
        except KeyboardInterrupt:
            log.info("inbound interrupted")
        finally:
            self.stop()

    def stop(self) -> None:
        if self._stop.is_set():
            return
        self._stop.set()
        if self.capture is not None:
            self.capture.stop()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        if self.player is not None:
            self.player.close()
        self.synthesizer.close()
        self.cue.close()
        log.info("inbound stopped")


__all__ = ["InboundPipeline", "default_monitor"]
