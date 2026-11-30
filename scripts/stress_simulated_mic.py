#!/usr/bin/env python3
"""Stress the live voice path with a simulated microphone and a RAM guard.

Why this exists
---------------
The live path starts at a PortAudio callback, so a machine without ``/dev/snd``
cannot exercise it. ``aivoice.audio.sim.SimulatedMic`` replaces that callback
with a paced thread; this script drives it through the real Pipeline threads
(VAD -> denoise -> STT -> LLM -> TTS -> bounded queues) and measures what a
long call costs in CPU and memory.

It refuses to cross a resource ceiling: the ceiling comes from the machine's RAM
tier, extra streams are admitted only when their model set fits under it, a
watchdog samples RSS every 25 ms with a safety margin, and the run aborts before
the limit, so the host is never OOM-killed and the result is a measurement, not
a crash.

Source
------
``--source auto`` (default) looks in ``/content`` for the first ``.wav`` or a
``.zip`` such as a real NOIZEUS archive (``babble_5dB.zip``, ``clean.zip``).
With nothing there it synthesises 120 s of cadence + pauses + noise locally, so
the run needs no corpus and no download.

``--fetch-noizeus`` downloads the real corpus archives into ``--content-dir``
first (free for non-commercial research; cite Hu & Loizou 2007). When the
source is a NOIZEUS file the report also carries the reference sentence, the
recognised transcript and the word error rate, gated by ``--wer-budget``.

Examples
--------
    python scripts/stress_simulated_mic.py --mode vad --speed 8 --duration 300
    python scripts/stress_simulated_mic.py --mode full --speed 1
    python scripts/stress_simulated_mic.py --mode full --speed 4 --streams 2
    python scripts/stress_simulated_mic.py --fetch-noizeus --content-dir content \\
        --mode full --sentence sp07

Exit codes: 0 pass, 2 bad source, 3 the memory guard tripped, 4 the audio run
timed out, 5 the transcript exceeded the WER budget.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

MB = 1024 * 1024


# --------------------------------------------------------------------------- #
# Host limits
# --------------------------------------------------------------------------- #
def _read_text(path: str) -> str | None:
    try:
        return Path(path).read_text(encoding="utf-8").strip()
    except OSError:
        return None


def mem_total_mb() -> int:
    raw = _read_text("/proc/meminfo")
    if raw:
        for line in raw.splitlines():
            if line.startswith("MemTotal:"):
                return int(int(line.split()[1]) / 1024)
    return 0


def mem_available_mb() -> int:
    raw = _read_text("/proc/meminfo")
    if raw:
        for line in raw.splitlines():
            if line.startswith("MemAvailable:"):
                return int(int(line.split()[1]) / 1024)
    return 0


def cgroup_mem_limit_mb() -> int | None:
    for path in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        raw = _read_text(path)
        if raw and raw.isdigit():
            value = int(raw)
            if value < 1 << 50:
                return value // MB
    return None


def swap_total_mb() -> int:
    raw = _read_text("/proc/meminfo")
    if raw:
        for line in raw.splitlines():
            if line.startswith("SwapTotal:"):
                return int(int(line.split()[1]) / 1024)
    return 0


# --------------------------------------------------------------------------- #
# Hardware tiers
# --------------------------------------------------------------------------- #
# A ceiling is a promise about the *host*, not just about this process: on a
# 4 GB laptop the call app, the OS and the browser still need memory. Each tier
# keeps a reserve and never exceeds a fraction of total RAM.
MEMORY_TIERS: tuple[tuple[int, float, int], ...] = (
    (4608, 0.65, 1024),   # 4 GB class: ~2.5 GB usable, 1.5 GB left to the host
    (9216, 0.75, 1536),   # 8 GB class: ~6 GB usable
    (18432, 0.80, 2048),  # 16 GB class
)
FALLBACK_TIER = (0.85, 3072)


def auto_ram_limit_mb(total_mb: int) -> int:
    """Ceiling for this machine, from its RAM tier (never a fixed number)."""
    if total_mb <= 0:
        return 512
    for upto, frac, reserve in MEMORY_TIERS:
        if total_mb <= upto:
            return max(256, min(int(total_mb * frac), total_mb - reserve))
    frac, reserve = FALLBACK_TIER
    return max(256, min(int(total_mb * frac), total_mb - reserve))


def stream_limit(cores: float, total_mb: int) -> int:
    """Concurrent pipelines this hardware can carry at conversational latency."""
    if total_mb <= 4608 or cores <= 2.5:
        return 1
    if total_mb <= 9216 or cores <= 4.5:
        return 2
    if cores <= 8.5:
        return 4
    return max(1, int(cores // 2))


def admits_stream(rss_mb: float, per_stream_mb: float, limit_mb: float) -> bool:
    """Admission control: can another pipeline load without crossing the ceiling?

    Polling cannot stop an allocation that is already inside onnxruntime, so the
    only reliable way to stay under a ceiling is to refuse the *next* stream
    before it starts loading models.
    """
    return rss_mb + per_stream_mb <= limit_mb


def guard_margin_mb(limit_mb: int) -> int:
    """Backstop headroom for allocations already in flight when the guard fires."""
    return max(128, int(0.10 * limit_mb))


def host_profile() -> dict[str, object]:
    limit = cgroup_mem_limit_mb()
    try:
        quota, period = (_read_text("/sys/fs/cgroup/cpu.max") or "").split()[:2]
        cores = round(int(quota) / int(period), 2) if quota != "max" else os.cpu_count()
    except (ValueError, TypeError):
        cores = os.cpu_count()
    return {
        "python": sys.version.split()[0],
        "platform": sys.platform,
        "cpu_count": os.cpu_count(),
        "cpu_cores_quota": cores,
        "mem_total_mb": mem_total_mb(),
        "mem_available_mb": mem_available_mb(),
        "cgroup_mem_limit_mb": limit,
        "swap_total_mb": swap_total_mb(),
        "loadavg": [round(v, 2) for v in os.getloadavg()],
    }


# --------------------------------------------------------------------------- #
# Resource guard
# --------------------------------------------------------------------------- #
@dataclass
class ResourceGuard:
    """Sample RSS/CPU of this process and stop the run before it hits a wall.

    The ceiling is ``ram_limit_mb - margin_mb``: the margin is headroom for a
    model allocation that is already inside a C++ library when the watchdog
    fires, which no amount of polling can cancel. Sampling is 25 ms so a jump is
    seen within one or two allocations rather than one 100 ms window.
    """

    ram_limit_mb: int
    cpu_limit_cores: float
    interval_s: float = 0.025
    margin_mb: int = 0
    peak_rss_mb: float = 0.0
    start_rss_mb: float = 0.0
    peak_cpu_cores: float = 0.0
    samples: int = 0
    tripped: str | None = None
    abort: threading.Event = field(default_factory=threading.Event)
    _thread: threading.Thread | None = None
    _stop: threading.Event = field(default_factory=threading.Event)

    def __post_init__(self) -> None:
        if self.margin_mb <= 0:
            self.margin_mb = guard_margin_mb(self.ram_limit_mb)

    def rss_mb(self) -> float:
        rss, _ = self._read()
        return rss

    def _read(self) -> tuple[float, float]:
        rss_mb = 0.0
        raw = _read_text("/proc/self/status") or ""
        for line in raw.splitlines():
            if line.startswith("VmRSS:"):
                rss_mb = int(line.split()[1]) / 1024
                break
        cpu_s = 0.0
        stat = _read_text("/proc/self/stat")
        if stat:
            fields = stat.rsplit(")", 1)[-1].split()
            cpu_s = (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")
        return rss_mb, cpu_s

    def start(self) -> ResourceGuard:
        self.start_rss_mb, cpu0 = self._read()
        wall0 = time.monotonic()
        self._cpu0, self._wall0 = cpu0, wall0

        def loop() -> None:
            while not self._stop.wait(self.interval_s):
                rss, cpu = self._read()
                self.samples += 1
                self.peak_rss_mb = max(self.peak_rss_mb, rss)
                elapsed = max(1e-9, time.monotonic() - self._wall0)
                self.peak_cpu_cores = max(self.peak_cpu_cores, (cpu - self._cpu0) / elapsed)
                trigger = self.ram_limit_mb - self.margin_mb
                if rss >= trigger:
                    self.tripped = (
                        f"rss {rss:.0f} MB >= trigger {trigger} MB "
                        f"(limit {self.ram_limit_mb} MB - margin {self.margin_mb} MB)"
                    )
                    self.abort.set()
                    return

        self._thread = threading.Thread(target=loop, name="aivoice-resource-guard", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        rss, _ = self._read()
        self.peak_rss_mb = max(self.peak_rss_mb, rss)

    def as_dict(self) -> dict[str, object]:
        return {
            "ram_limit_mb": self.ram_limit_mb,
            "trigger_mb": self.ram_limit_mb - self.margin_mb,
            "margin_mb": self.margin_mb,
            "cpu_limit_cores": self.cpu_limit_cores,
            "start_rss_mb": round(self.start_rss_mb, 1),
            "peak_rss_mb": round(self.peak_rss_mb, 1),
            "peak_cpu_cores": round(self.peak_cpu_cores, 2),
            "samples": self.samples,
            "tripped": self.tripped,
        }


# --------------------------------------------------------------------------- #
# One stream
# --------------------------------------------------------------------------- #
@dataclass
class StreamResult:
    index: int
    mode: str
    mic: dict
    metrics: dict[str, dict[str, float]]
    counters: dict[str, int]
    utterances: int = 0
    speech_s: float = 0.0
    output_wav: str = ""
    output_bytes: int = 0
    wall_s: float = 0.0
    worker_errors: int = 0
    transcript: str = ""
    _e2e_p95: float = 0.0


def _stats_dict(metrics) -> dict[str, dict[str, float]]:
    return {
        name: {
            "n": st.count,
            "p50": round(st.p50_ms, 2),
            "p95": round(st.p95_ms, 2),
            "max": round(st.max_ms, 2),
        }
        for name, st in sorted(metrics.summary().items())
    }


def run_vad_stream(
    index: int, audio: np.ndarray, cfg, *, speed: float, out_dir: Path,
    stop_event: threading.Event | None = None,
) -> StreamResult:
    """DSP-only tier: the real Silero VAD and denoiser, no models."""
    from aivoice.audio.sim import SimulatedMic
    from aivoice.audio.vad import build_segmenter
    from aivoice.metrics import Metrics
    from aivoice.stages.denoise import build_denoiser

    metrics = Metrics()
    segmenter = build_segmenter(cfg.vad, cfg.audio.capture_rate)
    denoiser = build_denoiser(cfg.denoise)
    denoiser.warmup()
    result = StreamResult(index=index, mode="vad", mic={}, metrics={}, counters={})
    started = time.monotonic()

    def on_frame(frame: np.ndarray) -> None:
        for seg in segmenter.feed(frame):
            result.utterances += 1
            result.speech_s += seg.duration_s
            with metrics.timer("denoise_ms"):
                denoiser.process(seg.audio, seg.sample_rate)

    mic = SimulatedMic(
        audio,
        sample_rate=cfg.audio.capture_rate,
        block_ms=cfg.audio.block_ms,
        on_frame=on_frame,
        speed=speed,
        stop_event=stop_event,
    ).start()
    mic.join()
    for seg in segmenter.flush():
        result.utterances += 1
        result.speech_s += seg.duration_s
        with metrics.timer("denoise_ms"):
            denoiser.process(seg.audio, seg.sample_rate)
    result.wall_s = time.monotonic() - started
    result.mic = mic.stats.as_dict()
    result.metrics = _stats_dict(metrics)
    result.counters = metrics.counters()
    return result


def run_full_stream(
    index: int, audio: np.ndarray, cfg, *, speed: float, out_dir: Path,
    stop_event: threading.Event | None = None,
) -> StreamResult:
    """The real Pipeline: threads, queues, barge-in, STT, LLM, TTS."""
    from aivoice.audio.io import WavPlayer
    from aivoice.audio.sim import SimulatedMic
    from aivoice.metrics import Metrics
    from aivoice.pipeline import Pipeline

    metrics = Metrics()
    out_dir.mkdir(parents=True, exist_ok=True)
    player = WavPlayer(out_dir / f"stream{index}_out.wav", cfg.tts.sample_rate).start(cfg.tts.sample_rate)
    pipe = Pipeline(cfg, metrics=metrics)
    started = time.monotonic()
    mic = SimulatedMic(
        audio,
        sample_rate=cfg.audio.capture_rate,
        block_ms=cfg.audio.block_ms,
        on_frame=None,
        speed=speed,
        stop_event=stop_event,
    )
    result = StreamResult(index=index, mode="full", mic={}, metrics={}, counters={})
    # Instrumentation only: the harness reads what STT finally produced without
    # changing the product code (the pipeline has no transcript callback).
    heard: list[str] = []
    log_transcript = pipe._log_transcript

    def capture(uid: int, raw: str, corrected: str, lang: str) -> None:
        if raw.strip():
            heard.append(raw.strip())
        log_transcript(uid, raw, corrected, lang)

    pipe._log_transcript = capture  # type: ignore[method-assign]
    try:
        # feed_frame is the public equivalent of the PortAudio callback
        mic.on_frame = pipe.feed_frame
        pipe.start(capture=mic, player=player)
        while mic.running:
            if pipe._fatal or (stop_event is not None and stop_event.is_set()):
                break
            time.sleep(0.05)
        mic.join(timeout=5.0)
        # Let the workers drain: the last utterance still has to finish
        # STT -> TTS, which is exactly the tail latency a live call pays.
        # Queue emptiness alone is not enough - a worker may be between a
        # dequeue and its next enqueue - so wait for the stage counters to stop
        # moving as well.
        drain_deadline = time.monotonic() + 120.0
        last_stt = -1
        settled_at: float | None = None
        while time.monotonic() < drain_deadline:
            stt_n = metrics.stats("stt_ms").count
            busy = (
                any(not q.empty() for q in (pipe._stt_q, pipe._llm_q, pipe._tts_q))
                or player.playing
                or stt_n != last_stt
            )
            last_stt = stt_n
            if busy:
                settled_at = None
            elif settled_at is None:
                settled_at = time.monotonic()
            elif time.monotonic() - settled_at >= 1.5:
                break
            time.sleep(0.05)
        result.wall_s = time.monotonic() - started
    finally:
        mic.stop()
        pipe.stop()
        player.close()

    result.mic = mic.stats.as_dict()
    result.transcript = " ".join(heard).strip()
    result.metrics = _stats_dict(metrics)
    result.counters = metrics.counters()
    # One e2e_first_audio sample is recorded per spoken utterance.
    e2e = result.metrics.get("e2e_first_audio_ms", {})
    if speed > 1.01 or float(e2e.get("p95", 0.0)) < 0:
        # The pipeline timestamps utterances on the audio timeline; when the
        # mic is accelerated those stamps run ahead of the wall clock, so the
        # figure is only meaningful at 1x (a real call).
        result.metrics.pop("e2e_first_audio_ms", None)
        e2e = {}
    result.utterances = int(e2e.get("n", 0))
    result.output_wav = str(player.path)
    result.output_bytes = player.path.stat().st_size if player.path.exists() else 0
    result._e2e_p95 = float(e2e.get("p95", 0.0))
    return result


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", default="auto", help="auto | synth | a .wav/.zip path")
    p.add_argument("--content-dir", default="/content", help="where auto looks for NOIZEUS files")
    p.add_argument("--fetch-noizeus", action="store_true",
                   help="download the real NOIZEUS archives into --content-dir first")
    p.add_argument("--sentence", default=None,
                   help="NOIZEUS sentence to pick from an archive, e.g. sp07")
    p.add_argument("--stt-model", default=None,
                   help="override stt.model, e.g. base.en (corpus accuracy runs)")
    p.add_argument("--wer-budget", type=float, default=0.35,
                   help="fail (exit 5) when the NOIZEUS word error rate exceeds this")
    p.add_argument("--mode", choices=["vad", "full"], default="full",
                   help="vad = VAD+denoise only (no models); full = the real pipeline")
    p.add_argument("--speed", type=float, default=1.0, help="send audio faster than real time (load test)")
    p.add_argument("--duration", type=float, default=120.0, help="synthetic cadence length in seconds")
    p.add_argument("--pad-s", type=float, default=0.0,
                   help="append silence after the source, as a live call keeps streaming")
    p.add_argument("--streams", type=int, default=1, help="concurrent simulated microphones")
    p.add_argument("--repeats", type=int, default=1, help="passes over the source per stream")
    p.add_argument("--ram-mb", type=int, default=0,
                   help="hard RSS ceiling; default: this machine's memory tier")
    p.add_argument("--ram-frac", type=float, default=None,
                   help="override the tier with a fraction of total RAM")
    p.add_argument("--per-stream-mb", type=int, default=650,
                   help="RSS a concurrent pipeline needs; admission control uses it")
    p.add_argument("--no-admission", action="store_true",
                   help="start every requested stream even past the ceiling")
    p.add_argument("--no-stream-clamp", action="store_true",
                   help="do not clamp --streams to this hardware's tier")
    p.add_argument("--stagger-s", type=float, default=2.0,
                   help="gap between stream starts, so model loads do not overlap")
    p.add_argument("--cpu-threads", type=int, default=None,
                   help="override stt.cpu_threads (0 = all logical cores)")
    p.add_argument("--omp-threads", type=int, default=None,
                   help="set OMP/MKL/OPENBLAS thread counts for the run")
    p.add_argument("--vad-threshold", type=float, default=None,
                   help="override vad.threshold (noisy audio tuning)")
    p.add_argument("--min-silence-ms", type=float, default=None,
                   help="override vad.min_silence_ms (turn-boundary tuning)")
    p.add_argument("--no-adaptive-endpoint", action="store_true",
                   help="disable adaptive endpointing (fixed min_silence_ms tail)")
    p.add_argument("--max-utterance-s", type=float, default=None,
                   help="override vad.max_utterance_s; short = STT starts mid-monologue");
    p.add_argument("--denoise-strength", type=float, default=None,
                   help="override denoise.strength (0..1)")
    p.add_argument("--timeout", type=float, default=0.0,
                   help="stop after N seconds (default: 90 s of audio per stream / speed)")
    p.add_argument("--json", default="logs/stress-sim-mic.json")
    p.add_argument("--out", default="out/stress-sim-mic")
    p.add_argument("--no-llm", action="store_true", default=True, help="disable the LLM stage (default)")
    p.add_argument("--llm", dest="no_llm", action="store_false", help="enable the LLM stage")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.omp_threads:
        for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            os.environ[key] = str(args.omp_threads)

    host = host_profile()
    limit_mb = host["cgroup_mem_limit_mb"] or host["mem_total_mb"] or 1024
    ram_limit = args.ram_mb or auto_ram_limit_mb(limit_mb)
    if args.ram_frac is not None:
        ram_limit = max(256, int(limit_mb * args.ram_frac))
    cores = float(host["cpu_cores_quota"] or host["cpu_count"] or 1)
    cpu_limit = cores * 0.95
    allowed_streams = stream_limit(cores, limit_mb)
    requested_streams = args.streams
    if args.streams > allowed_streams and not args.no_stream_clamp:
        args.streams = allowed_streams

    from aivoice.audio.sim import cadence_wav, resolve_source
    from aivoice.config import load_config

    content_dir = args.content_dir
    if args.fetch_noizeus:
        from aivoice.audio.noizeus import download

        print("== fetch ==")
        try:
            for path in download(content_dir):
                print(f"  {path}  {path.stat().st_size / 1e6:.1f} MB")
        except OSError as exc:
            print(f"fetch failed: {exc}", file=sys.stderr)
            print(
                "hint: --content-dir must be writable (try `--content-dir content`)",
                file=sys.stderr,
            )
            return 2

    audio: np.ndarray
    prefer = args.sentence
    if args.source == "synth":
        audio = cadence_wav(args.duration, 16000)
        label = f"synthetic:{args.duration:.0f}s"
    elif args.source == "auto":
        audio, label = resolve_source(content_dir, duration_s=args.duration, prefer=prefer)
    else:
        path = Path(args.source).expanduser()
        if not path.exists():
            print(f"source not found: {path}", file=sys.stderr)
            return 2
        if path.is_dir():
            audio, label = resolve_source(path, duration_s=args.duration, prefer=prefer)
        elif path.suffix.lower() == ".wav":
            from aivoice.audio.sim import read_audio

            audio, label = read_audio(path, 16000), f"wav:{path}"
        elif path.suffix.lower() == ".zip":
            from aivoice.audio.sim import load_archive

            loaded = load_archive(path, 16000, prefer=prefer)
            if loaded is None:
                print(f"zip contains no usable WAV: {path}", file=sys.stderr)
                return 2
            audio, label = loaded
        else:
            print(f"unsupported source: {path}", file=sys.stderr)
            return 2

    if args.pad_s > 0:
        # A corpus file stops the instant the sentence does; a live call keeps
        # streaming silence, so the turn ends on the VAD, not on shutdown.
        audio = np.concatenate(
            [audio, np.zeros(round(args.pad_s * 16000), dtype=np.float32)]
        )

    from aivoice.audio.noizeus import align, parse_clip

    clip = parse_clip(label)
    reference = clip.reference if clip is not None else None

    cfg = load_config()
    cfg.runtime.mode = "assistant"
    cfg.runtime.ptt = False
    cfg.runtime.auto_profile = False
    cfg.runtime.status_cue = "none"
    cfg.runtime.notify = False
    if args.no_llm:
        cfg.llm.enabled = False
    if args.stt_model:
        cfg.stt.model = args.stt_model
    if args.cpu_threads is not None:
        cfg.stt.cpu_threads = args.cpu_threads
    if args.vad_threshold is not None:
        cfg.vad.threshold = args.vad_threshold
    if args.min_silence_ms is not None:
        cfg.vad.min_silence_ms = int(args.min_silence_ms)
    if args.no_adaptive_endpoint:
        cfg.vad.adaptive_endpoint = False
    if args.max_utterance_s is not None:
        cfg.vad.max_utterance_s = float(args.max_utterance_s)
    if args.denoise_strength is not None:
        cfg.denoise.strength = args.denoise_strength

    audio_s = len(audio) / 16000.0
    if args.timeout > 0:
        budget_s = args.timeout
    else:
        budget_s = 90.0 + 45.0 * (args.repeats - 1)

    print("== host ==")
    for key, value in host.items():
        print(f"  {key:<22} {value}")
    print(f"  ram_ceiling_mb         {ram_limit}  (tier of {limit_mb} MB, "
          f"guard margin {guard_margin_mb(ram_limit)} MB)")
    print(f"  cpu_ceiling_cores      {cpu_limit:.2f}")
    print(f"  stream cap             {allowed_streams} for {cores:g} cores / {limit_mb} MB"
          + (f"  (requested {requested_streams}, clamped)" if requested_streams > args.streams else ""))
    print("== source ==")
    print(f"  {label}  ({audio_s:.1f} s @ 16000 Hz, peak {float(np.max(np.abs(audio))):.3f})")
    if clip is not None:
        detail = "clean" if clip.clean else f"{clip.noise} {clip.snr_db} dB"
        print(f"  NOIZEUS {clip.sentence_id} ({detail}): {clip.reference}")
    print(f"== run == mode={args.mode} speed={args.speed}x streams={args.streams} "
          f"repeats={args.repeats} llm={'off' if args.no_llm else 'on'}")

    guard = ResourceGuard(ram_limit_mb=ram_limit, cpu_limit_cores=cpu_limit).start()
    runner = run_vad_stream if args.mode == "vad" else run_full_stream
    out_dir = Path(args.out)
    results: list[StreamResult] = []
    refusals: list[dict[str, object]] = []
    deadline = time.monotonic() + budget_s
    timed_out = False
    from concurrent.futures import ThreadPoolExecutor, as_completed

    try:
        for r in range(args.repeats):
            if guard.abort.is_set() or time.monotonic() >= deadline:
                timed_out = time.monotonic() >= deadline
                break
            print(f"  pass {r + 1}/{args.repeats}: {args.streams} concurrent mic(s) ...", flush=True)
            started = time.monotonic()

            def one(i: int) -> StreamResult | None:
                # A stream that starts after the guard tripped would only add
                # more model memory, so refuse it outright.
                if guard.abort.is_set():
                    return None
                return runner(
                    i, audio, cfg, speed=args.speed, out_dir=out_dir, stop_event=guard.abort
                )

            with ThreadPoolExecutor(max_workers=max(1, args.streams)) as pool:
                futures = {}
                for i in range(args.streams):
                    if guard.abort.is_set():
                        break
                    if i > 0 and not args.no_admission:
                        current = guard.rss_mb()
                        if not admits_stream(current, args.per_stream_mb, ram_limit):
                            refusals.append(
                                {
                                    "stream": i + 1,
                                    "rss_mb": round(current, 1),
                                    "per_stream_mb": args.per_stream_mb,
                                    "limit_mb": ram_limit,
                                }
                            )
                            print(
                                f"    stream {i + 1} refused: {current:.0f} MB + "
                                f"{args.per_stream_mb} MB per stream > {ram_limit} MB ceiling",
                                flush=True,
                            )
                            break
                    futures[pool.submit(one, i)] = i
                    # Model loading is one big allocation per stage; letting two
                    # streams load at once is what pushed RSS past the ceiling
                    # before the watchdog could react.
                    time.sleep(max(0.0, args.stagger_s))
                for fut in as_completed(futures, timeout=max(1.0, deadline - time.monotonic())):
                    res = fut.result()
                    if res is None:
                        continue
                    res.wall_s = time.monotonic() - started
                    results.append(res)
                    print(
                        f"    stream {res.index + 1}: {res.utterances} spoken, "
                        f"{res.mic.get('frames', 0)} frames, {res.wall_s:.1f} s, "
                        f"peak {guard.peak_rss_mb:.0f} MB",
                        flush=True,
                    )
    except TimeoutError:
        timed_out = True
    finally:
        guard.stop()

    total_audio = sum(float(r.mic.get("audio_s", 0.0)) for r in results)
    total_wall = max((r.wall_s for r in results), default=0.0)
    transcript = " ".join(r.transcript for r in results if r.transcript).strip()
    score: dict[str, object] | None = None
    if reference is not None and results:
        # Score each microphone separately: concatenating two streams would
        # count the same sentence twice and inflate the error rate.
        scores = [align(reference, r.transcript) for r in results]
        mean_wer = sum(float(s["wer"]) for s in scores) / len(scores)
        score = dict(scores[0])
        score["wer"] = round(mean_wer, 3)
        score["budget"] = args.wer_budget
        score["passed"] = bool(mean_wer <= args.wer_budget)
        if len(scores) > 1:
            score["per_stream"] = scores
        if clip is not None:
            score["clip"] = clip.as_dict()
    summary = {
        "host": host,
        "source": {"label": label, "audio_s": round(audio_s, 2), "wer": score},
        "config": {
            "mode": args.mode, "speed": args.speed, "streams": args.streams,
            "repeats": args.repeats, "llm": not args.no_llm, "sentence": args.sentence,
            "stt_model": cfg.stt.model, "stt_cpu_threads": cfg.stt.cpu_threads,
            "vad_threshold": cfg.vad.threshold, "min_silence_ms": cfg.vad.min_silence_ms,
            "adaptive_endpoint": cfg.vad.adaptive_endpoint,
            "max_utterance_s": cfg.vad.max_utterance_s,
            "denoise_strength": cfg.denoise.strength,
        },
        "admission": {
            "requested_streams": requested_streams,
            "allowed_streams": allowed_streams,
            "per_stream_mb": args.per_stream_mb,
            "refused": refusals,
        },
        "guard": guard.as_dict(),
        "totals": {
            "streams_completed": len(results),
            "audio_s": round(total_audio, 2),
            "wall_s": round(total_wall, 2),
            "realtime_factor": round(total_audio / total_wall, 2) if total_wall else 0.0,
            "utterances": sum(r.utterances for r in results),
            "output_bytes": sum(r.output_bytes for r in results),
        },
        "streams": [
            {
                "index": r.index, "mode": r.mode, "utterances": r.utterances,
                "wall_s": round(r.wall_s, 2), "mic": r.mic, "metrics": r.metrics,
                "counters": r.counters, "output_wav": r.output_wav,
                "output_bytes": r.output_bytes, "transcript": r.transcript,
            }
            for r in results
        ],
        "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    out_json = Path(args.json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")

    print("\n== result ==")
    print(f"  peak RSS        {guard.peak_rss_mb:.0f} MB of {ram_limit} MB ceiling "
          f"({100.0 * guard.peak_rss_mb / max(1, ram_limit):.1f}%)")
    print(f"  peak CPU        {guard.peak_cpu_cores:.2f} of {cores:.0f} cores "
          f"({100.0 * guard.peak_cpu_cores / max(1.0, cores):.0f}%)")
    print(f"  audio / wall    {total_audio:.1f} s / {total_wall:.1f} s "
          f"(RTF {summary['totals']['realtime_factor']}x)")
    print(f"  utterances      {summary['totals']['utterances']}")
    if refusals:
        print(f"  refused streams {len(refusals)} (admission control, ceiling kept)")
    print(f"  report          {out_json}")
    worst = max((r._e2e_p95 for r in results if getattr(r, "_e2e_p95", 0)), default=0.0)
    if worst:
        print(f"  e2e first audio p95  {worst:.0f} ms")
    if score is not None:
        print(f"  transcript      {transcript or '(nothing recognised)'}")
        verdict = "pass" if score["passed"] else "FAIL"
        streams_note = f" across {args.streams} streams" if args.streams > 1 else ""
        print(f"  WER             {score['wer']:.3f} of {score['reference_words']} words"
              f"{streams_note} ({verdict} at budget {args.wer_budget:.2f})")

    if guard.tripped:
        print(f"  GUARD TRIPPED: {guard.tripped}", file=sys.stderr)
        return 3
    if timed_out:
        print("  TIMEOUT before the run finished", file=sys.stderr)
        return 4
    if score is not None and not score["passed"]:
        print(
            f"  WER {score['wer']:.3f} exceeds the {args.wer_budget:.2f} budget",
            file=sys.stderr,
        )
        return 5
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
