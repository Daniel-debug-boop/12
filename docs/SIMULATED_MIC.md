# Simulated microphone: offline stress test

The live path begins at a PortAudio callback, so a CI runner, container or
Codespace without `/dev/snd` cannot exercise it. `aivoice.audio.sim` replaces
that callback with a paced thread and feeds the **real** pipeline threads
(VAD → denoise → STT → LLM → TTS → bounded queues). `scripts/stress_simulated_mic.py`
drives it and enforces a memory ceiling.

```bash
python scripts/stress_simulated_mic.py --mode vad  --speed 8 --duration 300
python scripts/stress_simulated_mic.py --mode full --speed 1
python scripts/stress_simulated_mic.py --mode full --speed 1 --streams 2
python scripts/stress_simulated_mic.py --source /content/Clean.zip
```

Requires the runtime dependencies (`requirements-core.lock`) and, for
`--mode full`, `aivoice download --only vad --only stt --only tts` (or
`aivoice download`). `--mode vad` needs no models at all.

## Audio source

Order used by `--source auto`:

1. the first `.wav` in `--content-dir` (default `/content`),
2. the first usable `.wav` inside any `.zip` there — NOIZEUS `Clean.zip` or a
   noisy archive; `Clean.wav` is deliberately *not* preferred, so denoise and
   VAD have a noisy signal to work on,
3. otherwise a locally synthesised 120 s cadence: harmonic speech-like bursts
   with a 4 Hz syllabic envelope, 1.2–2.8 s pauses, a −52 dBFS noise floor and
   50 Hz mains hum. Deterministic for a given `--duration` and seed, no
   download, no corpus licence.

Archive entries with absolute paths or `..` are skipped, not extracted.
NOIZEUS is free for non-commercial research use; check its terms before
commercial use, and prefer the synthetic cadence for anything shipped.

`/content` is writable on Colab; on this container it is read-only (no
passwordless `sudo`), so use the repository-local `content/` directory and
`--content-dir content`, or pass `--source path/to/file.wav`.

## Resource guard

The script prints the detected host limits and sets a soft RSS ceiling from the
cgroup limit (or `MemTotal`) and `--ram-frac` (default 0.75). A watchdog samples
`/proc/self/status` every 100 ms; on a breach it stops the microphone, stops
queueing work and exits **3**. `--ram-mb` overrides the ceiling.

The ceiling is soft: a single large allocation (loading several model sets at
once) can overshoot a sample window. Stream starts are staggered so the guard
can trip between them, and `--ram-mb` should stay below the host limit. The
script never allocates memory to "find" the limit — it measures the pipeline.

## Measured results

Host for these runs: Ubuntu 24.04 under gVisor, **2 vCPU, 4096 MB RAM, no swap,
8 GB workspace**, no sound device, Python 3.12. Models: faster-whisper tiny
INT8 + Piper `en_US-joe-medium` + Silero VAD int8. The LLM stage was disabled:
Gemma weights require the owner's separate acceptance of the Gemma Terms and
`llama-cpp-python`, neither of which is part of the default install.

| Run | Audio | Wall | RTF | Spoken | Peak RSS | Peak CPU | STT p50 | TTS p50 | e2e p95 |
|-----|-------|------|-----|--------|----------|----------|---------|---------|---------|
| VAD+denoise, 8× | 120 s | 15.1 s | 7.97× | — | 166 MB | 0.50 / 2 | — | — | — |
| Full, 1× | 120 s | 125.0 s | 0.96× | 24 | 890 MB | 1.41 / 2 | 579 ms | 65 ms | 831 ms |
| Full, 4× | 120 s | 34.1 s | 3.52× | 4 | 886 MB | 1.37 / 2 | 634 ms | 68 ms | n/a (accelerated) |
| Full, 2 mics, 1× | 120 s | 66.3 s | 1.81× | 19 | 1424 MB | 1.64 / 2 | 1190 ms | 111 ms | 1522 ms |
| Full, 3 mics, 1× | 90 s | 39.7 s | 2.27× | 2 | 1779 MB | 1.70 / 2 | 1640 ms | 362 ms | 2128 ms |
| Guard trip, ceiling 1200 MB | 0 s fed | 7.3 s | — | 0 | 1599 MB | 1.56 / 2 | — | — | exit 3 |
| NOIZEUS-style noisy zip, 1× | 7.3 s | 12.2 s | 0.60× | 1 | 825 MB | 1.29 / 2 | 643 ms | 65 ms | 712 ms |

What the numbers mean:

- **One real-time call fits comfortably.** At 1× the pipeline used 890 MB of
  4 GB and 70% of two cores, with 0.83 s p95 from end of speech to first audio.
  That p95 is the product's headline latency, measured on the real stages.
- **STT dominates.** 579 ms p50, ~88% of the stage budget; Piper is 65 ms and
  denoise 4 ms. More cores help STT (`stt.cpu_threads`), not the guard.
- **A second microphone costs ~530 MB and doubles STT latency** (1190 ms p50,
  1.52 s p95): two pipeline instances each load their own model set and share
  two cores. Three concurrent mics reach 1.78 GB and 2.13 s p95, with only
  partial output — this is a server-class workload, not a desktop one.
- **The ceiling is real but soft.** With `--ram-mb 1200` the watchdog fired at
  1221 MB, stopped feeding and exited 3; concurrent model loading still pushed
  the process to 1599 MB before it settled. Plan the ceiling below the host
  limit with that headroom.
- **Accelerated feeds distort end-to-end latency.** The pipeline timestamps
  utterances on the audio timeline; at `--speed 4` that runs ahead of the wall
  clock, so `e2e_first_audio_ms` is suppressed for `speed > 1`.
- **NOIZEUS-style noisy input survives the chain.** Piper speech mixed with
  white noise at 0.35× the speech standard deviation, played from a zip the
  harness picked up automatically, produced
  `the quarterly review is scheduled for tuesday at 430 please bring the
  corrected figures in the custard contract` — **WER 0.211** against the
  reference, inside the 0.35 E2E budget, through VAD segmentation, denoise and
  tiny-whisper. Disfluent numbers (`four thirty` → `430`) and near-miss nouns
  (`customer` → `custard`) are the residual errors.

The synthetic cadence is not speech, so tiny-whisper hallucinates a fixed
phrase on it (`Thanks for watching!`). That is expected and is exactly why the
harness prefers a dropped corpus file; use `--mode vad` when only the DSP tier
matters.

## GitHub Codespaces

A default 2-core Codespace has the same shape as the host above (2 vCPU, 8 GB,
no audio). Install and run:

```bash
python3 -m venv /tmp/venv && /tmp/venv/bin/pip install -r requirements-core.lock
/tmp/venv/bin/pip install piper-tts
/tmp/venv/bin/python -m aivoice download --only vad --only stt --only tts
/tmp/venv/bin/python scripts/stress_simulated_mic.py --mode full --speed 1
```

Codespaces has 8 GB, so two concurrent mics (1.5 GB) are safe; keep `--streams`
at or below the core count for meaningful latency, and leave the default
`--ram-frac` in place.

## Reporting

Every run writes `--json` (default `logs/stress-sim-mic.json`) with the host
profile, source label, guard samples, per-stream stage percentiles, barge-in
counters and the rendered output WAV path. That file is the artifact to attach
to a performance regression report; `out/` and `logs/` are git-ignored.
