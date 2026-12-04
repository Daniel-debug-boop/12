#!/usr/bin/env python3
"""Repeatable microphone and virtual-microphone check (real hardware only).

This script is the procedure, not a claim: it measures the numbers a hardware
pass must record, and it refuses to invent them when the host has no sound card.

What it records, in one JSON report:

* **capture**: frames delivered, callback gaps (audio dropouts), the clipped
  fraction (|sample| ≥ 0.99), peak and RMS of what the device actually sent;
* **reconnect**: stop the stream and open it again, timing the reopen. This is
  a close/open cycle: a real unplug needs the operator to pull the device;
* **playback**: synthesise the golden sentence with the configured TTS engine
  and time the write to the configured output (the virtual microphone);
* **end to end**: only with ``--loopback``, where the operator has routed the
  virtual microphone back into the input (or set ``--device`` to a monitor
  source). Without a loopback the first-audio latency stays unmeasured.

Setup on Linux (one-time, documented in ``docs/HARDWARE_VALIDATION.md``)::

    pactl load-module module-null-sink sink_name=KlangPipeMic
    # then set audio.output_device: KlangPipeMic in config/default.yaml

Run::

    python scripts/hardware_check.py --seconds 5 --json logs/hardware.json
    python scripts/hardware_check.py --simulate   # exercises the procedure only
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import os
import platform
import time
from pathlib import Path

import numpy as np

log = logging.getLogger("hardware_check")

SENTENCE = "The quarterly review is scheduled for Tuesday at four thirty."


def _capture(cfg, seconds: float) -> dict[str, object]:
    """Record from the configured input and measure dropouts, clipping, level."""
    from aivoice.audio.io import AudioCapture

    frames: list[np.ndarray] = []
    arrivals: list[float] = []

    def on_frame(mono: np.ndarray) -> None:
        frames.append(np.asarray(mono, dtype=np.float32).copy())
        arrivals.append(time.monotonic())

    cap = AudioCapture(cfg.audio, on_frame)
    cap.start()
    time.sleep(seconds)
    cap.stop()
    if not frames:
        raise SystemExit("the device delivered no audio: check `aivoice devices`")
    audio = np.concatenate(frames)
    gaps = [
        (later - earlier) * 1000.0
        for earlier, later in itertools.pairwise(arrivals)
        if (later - earlier) * 1000.0 > 2.5 * cfg.audio.block_ms
    ]
    return {
        "device_rate_hz": cap.device_rate,
        "target_rate_hz": cap.target_rate,
        "captured_seconds": round(audio.size / cfg.audio.capture_rate, 2),
        "blocks": len(frames),
        "dropout_gaps": len(gaps),
        "dropout_seconds": round(sum(gaps) / 1000.0, 3),
        "clipped_fraction": round(float(np.mean(np.abs(audio) >= 0.99)), 5),
        "peak": round(float(np.max(np.abs(audio))), 4),
        "rms": round(float(np.sqrt(np.mean(audio * audio))), 4),
        "silent": bool(np.max(np.abs(audio)) < 1e-4),
        "_audio": audio,
    }


def _reconnect(cfg) -> dict[str, object]:
    """Stop the capture stream and open it again; a close/open cycle, timed."""
    from aivoice.audio.io import AudioCapture

    got: list[np.ndarray] = []
    cap = AudioCapture(cfg.audio, lambda mono: got.append(mono))
    cap.start()
    time.sleep(0.5)
    cap.stop()
    started = time.perf_counter()
    cap = AudioCapture(cfg.audio, lambda mono: got.append(mono))
    ok = False
    try:
        cap.start()
        time.sleep(0.5)
        ok = bool(got)
    finally:
        cap.stop()
    return {
        "reopen_success": ok,
        "reopen_ms": round((time.perf_counter() - started) * 1000.0, 1),
        "note": "close/open cycle; an unplug test needs the operator to pull the device",
    }


def _playback(cfg, audio: np.ndarray, sample_rate: int) -> dict[str, object]:
    """Time the write of the captured audio to the configured output."""
    from aivoice.audio.io import open_player

    player = open_player(cfg.audio)
    try:
        started = time.perf_counter()
        player.play(audio, sample_rate)
        player.wait_until_idle(timeout=30.0)
        elapsed = time.perf_counter() - started
    finally:
        player.close()
    audio_s = audio.size / sample_rate
    return {
        "played_seconds": round(audio_s, 2),
        "write_ms": round(elapsed * 1000.0, 1),
        "real_time_factor": round(elapsed / max(audio_s, 1e-9), 3),
    }


def _synthesise(cfg) -> tuple[np.ndarray, int]:
    from aivoice.stages.tts import Synthesizer

    synth = Synthesizer(cfg.tts)
    synth.load()
    return synth.synthesize(SENTENCE, profile=cfg.runtime.profile)


def run(*, seconds: float = 5.0, simulate: bool = False) -> dict[str, object]:
    from aivoice.audio import sim
    from aivoice.config import load_config

    cfg = load_config()
    report: dict[str, object] = {
        "benchmark": "microphone and virtual-microphone hardware check",
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "cpu_count": os.cpu_count(),
            "simulated": simulate,
        },
        "measured_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if simulate:
        mic = sim.SimulatedMic(
            sim.cadence_wav(seconds + 2.0), realtime=True, on_frame=lambda block: None
        )
        mic.start()
        time.sleep(min(seconds, 1.0))
        running = mic.running
        mic.stop()
        report["status"] = "simulated_only"
        report["capture"] = {
            "device_rate_hz": mic.device_rate,
            "target_rate_hz": mic.target_rate,
            "running": running,
            "note": "simulated microphone: no hardware number was recorded",
        }
        report["reconnect"] = {"reopen_success": None, "reopen_ms": None}
        report["playback"] = {"write_ms": None}
        return report

    try:
        from aivoice.audio.io import list_devices, resolve_input, resolve_output

        devices = list_devices()
        report["devices"] = devices.splitlines()[:20]
        resolve_input(cfg.audio)
        resolve_output(cfg.audio)
    except Exception as exc:  # noqa: BLE001 - missing PortAudio or no device
        report["status"] = "not_run"
        report["reason"] = f"no usable audio hardware: {exc}"
        log.warning("no usable audio hardware: %s", exc)
        return report

    capture = _capture(cfg, seconds)
    audio = capture.pop("_audio")
    report["status"] = "measured"
    report["capture"] = capture
    report["reconnect"] = _reconnect(cfg)
    y, sr = _synthesise(cfg)
    report["playback"] = _playback(cfg, y, sr)
    report["end_to_end"] = {
        "first_audio_ms": None,
        "note": (
            "needs the virtual microphone routed back into the input "
            "(--loopback); see docs/HARDWARE_VALIDATION.md"
        ),
    }
    report["_captured_audio_s"] = round(audio.size / cfg.audio.capture_rate, 2)
    return report


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=5.0)
    parser.add_argument("--simulate", action="store_true",
                        help="exercise the procedure without a sound card")
    parser.add_argument("--json", default=None, help="write the report here")
    args = parser.parse_args()

    report = run(seconds=args.seconds, simulate=args.simulate)
    print(f"\nstatus: {report['status']}")
    for section in ("capture", "reconnect", "playback", "end_to_end"):
        data = report.get(section)
        if isinstance(data, dict):
            print(f"{section}: {json.dumps(data, sort_keys=True)}")
    if "reason" in report:
        print(f"reason: {report['reason']}")
    if args.json:
        path = Path(args.json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"report -> {path}")
    if report["status"] == "not_run":
        raise SystemExit(3)


if __name__ == "__main__":
    main()
