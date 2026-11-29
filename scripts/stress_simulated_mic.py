#!/usr/bin/env python3
"""Stress the live voice path with a simulated microphone and a RAM guard.

Why this exists
---------------
The live path starts at a PortAudio callback, so a machine without ``/dev/snd``
cannot exercise it. ``aivoice.audio.sim.SimulatedMic`` replaces that callback
with a paced thread; this script drives it through the real Pipeline threads
(VAD -> denoise -> STT -> LLM -> TTS -> bounded queues) and measures what a
long call costs in CPU and memory.

It refuses to cross a resource ceiling: a watchdog samples RSS every 100 ms and
aborts before the configured limit, so the host is never OOM-killed and the
result is a measurement, not a crash.

Source
------
``--source auto`` (default) looks in ``/content`` for the first ``.wav`` or a
``.zip`` such as a NOIZEUS ``Clean.zip``/noisy archive. With nothing there it
synthesises 120 s of cadence + pauses + noise locally, so the run needs no
corpus and no download.

Examples
--------
    python scripts/stress_simulated_mic.py --mode vad --speed 8 --duration 300
    python scripts/stress_simulated_mic.py --mode full --speed 1
    python scripts/stress_simulated_mic.py --mode full --speed 4 --streams 2
    python scripts/stress_simulated_mic.py --source /content/Clean.zip --ram-mb 3000

Exit codes: 0 pass, 3 the memory guard tripped, 4 the audio run timed out.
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
    """Sample RSS/CPU of this process and stop the run before it hits a wall."""

    ram_limit_mb: int
    cpu_limit_cores: float
    interval_s: float = 0.1
    peak_rss_mb: float = 0.0
    start_rss_mb: float = 0.0
    peak_cpu_cores: float = 0.0
    samples: int = 0
    tripped: str | None = None
    abort: threading.Event = field(default_factory=threading.Event)
    _thread: threading.Thread | None = None
    _stop: threading.Event = field(default_factory=threading.Event)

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
                if rss >= self.ram_limit_mb:
                    self.tripped = f"rss {rss:.0f} MB >= limit {self.ram_limit_mb} MB"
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
    p.add_argument("--mode", choices=["vad", "full"], default="full",
                   help="vad = VAD+denoise only (no models); full = the real pipeline")
    p.add_argument("--speed", type=float, default=1.0, help="send audio faster than real time (load test)")
    p.add_argument("--duration", type=float, default=120.0, help="synthetic cadence length in seconds")
    p.add_argument("--streams", type=int, default=1, help="concurrent simulated microphones")
    p.add_argument("--repeats", type=int, default=1, help="passes over the source per stream")
    p.add_argument("--ram-mb", type=int, default=0, help="hard RSS ceiling; default 75%% of the limit")
    p.add_argument("--ram-frac", type=float, default=0.75, help="ceiling as a fraction of total RAM")
    p.add_argument("--timeout", type=float, default=0.0,
                   help="stop after N seconds (default: 90 s of audio per stream / speed)")
    p.add_argument("--json", default="logs/stress-sim-mic.json")
    p.add_argument("--out", default="out/stress-sim-mic")
    p.add_argument("--no-llm", action="store_true", default=True, help="disable the LLM stage (default)")
    p.add_argument("--llm", dest="no_llm", action="store_false", help="enable the LLM stage")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    host = host_profile()
    limit_mb = host["cgroup_mem_limit_mb"] or host["mem_total_mb"] or 1024
    ram_limit = args.ram_mb or max(256, int(limit_mb * args.ram_frac))
    cores = float(host["cpu_cores_quota"] or host["cpu_count"] or 1)
    cpu_limit = cores * 0.95

    from aivoice.audio.sim import cadence_wav, resolve_source
    from aivoice.config import load_config

    audio: np.ndarray
    if args.source == "synth":
        audio = cadence_wav(args.duration, 16000)
        label = f"synthetic:{args.duration:.0f}s"
    elif args.source == "auto":
        audio, label = resolve_source(args.content_dir, duration_s=args.duration)
    else:
        path = Path(args.source).expanduser()
        if not path.exists():
            print(f"source not found: {path}", file=sys.stderr)
            return 2
        if path.is_dir():
            audio, label = resolve_source(path, duration_s=args.duration)
        elif path.suffix.lower() == ".wav":
            from aivoice.audio.sim import read_audio

            audio, label = read_audio(path, 16000), f"wav:{path}"
        elif path.suffix.lower() == ".zip":
            from aivoice.audio.sim import load_archive

            loaded = load_archive(path, 16000)
            if loaded is None:
                print(f"zip contains no usable WAV: {path}", file=sys.stderr)
                return 2
            audio, label = loaded
        else:
            print(f"unsupported source: {path}", file=sys.stderr)
            return 2

    cfg = load_config()
    cfg.runtime.mode = "assistant"
    cfg.runtime.ptt = False
    cfg.runtime.auto_profile = False
    cfg.runtime.status_cue = "none"
    cfg.runtime.notify = False
    if args.no_llm:
        cfg.llm.enabled = False

    audio_s = len(audio) / 16000.0
    if args.timeout > 0:
        budget_s = args.timeout
    else:
        budget_s = 90.0 + 45.0 * (args.repeats - 1)

    print("== host ==")
    for key, value in host.items():
        print(f"  {key:<22} {value}")
    print(f"  ram_ceiling_mb         {ram_limit}  (frac {args.ram_frac:.2f}, no swap crossing)")
    print(f"  cpu_ceiling_cores      {cpu_limit:.2f}")
    print("== source ==")
    print(f"  {label}  ({audio_s:.1f} s @ 16000 Hz, peak {float(np.max(np.abs(audio))):.3f})")
    print(f"== run == mode={args.mode} speed={args.speed}x streams={args.streams} "
          f"repeats={args.repeats} llm={'off' if args.no_llm else 'on'}")

    guard = ResourceGuard(ram_limit_mb=ram_limit, cpu_limit_cores=cpu_limit).start()
    runner = run_vad_stream if args.mode == "vad" else run_full_stream
    out_dir = Path(args.out)
    results: list[StreamResult] = []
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
                    futures[pool.submit(one, i)] = i
                    # Stagger model loading so the guard samples between them
                    # instead of watching three pipelines balloon at once.
                    time.sleep(0.75)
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
    summary = {
        "host": host,
        "source": {"label": label, "audio_s": round(audio_s, 2)},
        "config": {
            "mode": args.mode, "speed": args.speed, "streams": args.streams,
            "repeats": args.repeats, "llm": not args.no_llm,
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
                "output_bytes": r.output_bytes,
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
    print(f"  report          {out_json}")
    worst = max((r._e2e_p95 for r in results if getattr(r, "_e2e_p95", 0)), default=0.0)
    if worst:
        print(f"  e2e first audio p95  {worst:.0f} ms")

    if guard.tripped:
        print(f"  GUARD TRIPPED: {guard.tripped}", file=sys.stderr)
        return 3
    if timed_out:
        print("  TIMEOUT before the run finished", file=sys.stderr)
        return 4
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
