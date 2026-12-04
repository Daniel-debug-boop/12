# Real-world audio reliability benchmark

This is the repeatable evidence that AIVoice works outside controlled
recordings.  It is deliberately a *matrix*, not a single impressive number:
every condition is run through the same audio path and scored on the same
metrics, so a regression in one corner shows up instead of being hidden by an
average.

## What it covers

Conditions (see `aivoice/audio/reliability.py`):

* **quiet** -- clean speech, no added noise (quiet room).
* **street** -- street noise at 10 dB SNR.
* **fan** -- fan / air-conditioner noise at 5 dB SNR.
* **overlapping_voices** -- two speakers (babble) at 0 dB SNR.
* **car** -- car noise at 0 dB SNR (from NOIZEUS).

Distances: **near** (gain 1.0), **mid** (0.5 + 6 kHz low-pass),
**far** (0.25 + 3 kHz low-pass).

Metrics per cell:

* WER against the published reference sentence (when STT + a reference exist).
* First-audio / end-to-end latency (wall time of the STT pass).
* Dropped audio (late blocks from the paced simulated microphone).
* Peak RSS (CPU/RAM proxy).

Additional scenarios:

* **Long sessions** -- the speech clip tiled N times, checking the path stays
  stable and does not drop frames over time.
* **Interruptions** -- a 1 s dropout injected mid-clip; recovery is reported.
* **Recovery after errors** -- an STT failure mid-run must not kill the pipeline.

## Audio sources (open source)

Fetched by `scripts/fetch_bench_audio.py` (see `aivoice/audio/bench_corpus.py`):

* **NOIZEUS** (Hu & Loizou, 2007) -- free for non-commercial research; 8 real
  noises at 0/5/10/15 dB over 30 IEEE sentences.  Cite the paper.
* **MS-SNSD** (Microsoft, MIT) -- CC0 Freesound noise clips, including
  `AirConditioner` (fan) and `Babble` (overlapping voices).

Nothing is redistributed: the audio is downloaded on demand into `content/bench`
(git-ignored).  The manifest (`content/bench/manifest.json`) records the
licence and attribution for every file.

## Running

```bash
# 1. Get the audio (once).
python scripts/fetch_bench_audio.py

# 2. Run the benchmark.
python scripts/bench_audio_reliability.py --audio-dir content/bench \\
    --json logs/audio-reliability.json
```

STT is optional: if `faster-whisper` is installed and models are available, WER
is scored; otherwise the run still measures the audio path and reports
`wer: null`.  No sound card is required.  `AIVOICE_BENCH_STT_MODEL` overrides
the Whisper model (default `tiny`).

## Interpreting results

The goal is *consistency across difficult conditions*, not one good number.
A release is healthy when WER and latency stay within budget on every cell of
the matrix, dropped audio is zero, and long sessions / interruptions recover.
Record the JSON in `logs/` and attach it to performance reports.

## Mid-session device recovery

When a capture or playback device dies mid-call (USB unplug, PulseAudio /
PipeWire restart, Bluetooth dropout) the pipeline reopens it transparently
instead of failing the whole session. Controlled by
`aivoice.config.RecoveryConfig`:

* `recovery.enabled` — master switch (default `true`).
* `recovery.max_consecutive_errors` — callback errors before recovery triggers
  (default `5`).
* `recovery.recovery_attempts` — reopen attempts per recovery cycle
  (default `5`).
* `recovery.recovery_backoff_s` / `recovery.recovery_max_backoff_s` —
  exponential backoff bounds (default `1.0` / `30.0` s).
* `recovery.recovery_max_cycles` — total cycles before giving up
  (default `3`).
* `recovery.health_check_interval_s` — watchdog poll interval
  (default `1.0` s).

The `Pipeline` runs a `_health_worker` thread that polls
`AudioCapture.is_healthy()` / `AudioPlayer.is_healthy()` every
`health_check_interval_s` seconds. On unhealthy it calls `recover()`, which
reopens the stream with backoff. If `recovery_max_cycles` cycles are exhausted,
`_fatal` is set and `run_forever()` raises `StageError` so the operator can
restart. Both capture and playback recover independently, so a single device
loss does not take down the other.


## Rescue model: measured cost and memory policy

The second-pass rescue model is only useful if its cost is known. On real
weights (`scripts/bench_rescue_memory.py`):

| Measurement | Value |
|---|---|
| Machine | 4 vCPU / 8 GB RAM (the assignment's rescue-memory target) |
| First-pass model | `faster-whisper-base.en` (4.92 s clip) |
| Rescue model | `faster-whisper-small` |
| First pass, warm | 470 ms |
| Rescue, cold (load + decode) | 1865 ms |
| Rescue, warm | 1261 ms |
| Current RSS baseline | 89.6 MB |
| Current RSS with the first model | 698.8 MB |
| Current RSS with the rescue model | 2131.1 MB (+1432.3 MB) |
| Current RSS after `close()` | 3192.8 MB (references dropped; the allocator kept pages) |
| Peak RSS (kernel high-water mark) | 3192.8 MB |

**Current is not peak.** `peak_rss_mb()` read `psutil.Process().memory_info().rss`,
which is the live value: it falls when a model is freed, so a report labelled
"peak" could have been the lowest number of the run. It now reads the kernel's
`ru_maxrss` high-water mark, and `current_rss_mb()` returns the live value; each
report carries both and the printout labels them.

Policy measured on both settings, three uncertain turns each: `rescue_cache=false`
leaves the rescue model unloaded after every pass (`loaded_after_each_rescue`
`[False, False, False]`, RSS 2241 -> 2855 MB), `rescue_cache=true` keeps it
loaded (`[True, True, True]`, RSS 2855 -> 3193 MB). `close()` dropped both model
references on every run. Measured on Linux-4.19.0-gvisor-x86_64-with-glibc2.39, 4 vCPU / 8 GB, INT8, 4 threads.

`stt.rescue_cache` picks the policy. `true` (default) loads the rescue model on
the first uncertain turn and keeps it for the rest of the call: no reload, but
its RSS is held. `false` closes it right after each rescue pass, so the next
uncertain turn pays the load again:

```bash
aivoice run --set stt.rescue_cache=false
```

Both policies drop the model reference on `Transcriber.close()`, which the
pipeline calls in `stop()` (`first_model_released` / `rescue_released` in the
JSON report). RSS after close may stay above baseline when the allocator keeps
freed pages; the script prints what it measured, not a hoped-for number.

## What still needs real hardware

Covered by `tests/test_audio_recovery.py` with mocked sounddevice: callback
status errors tripping the health threshold, reopen retry/backoff, exhaustion
raising `AudioRecoveryError`, simultaneous capture and playback failure,
repeated reopen failures followed by success, watchdog shutdown mid-recovery,
bounded `Pipeline.stop()`, and the passthrough watchdog.

`scripts/hardware_check.py` is the repeatable procedure (\[`HARDWARE_VALIDATION.md`](HARDWARE_VALIDATION.md)):
without PortAudio or a usable device it exits `3` with `status: not_run`. On this
container it did exactly that (`no usable audio hardware: PortAudio library not
found`); the simulated run exercises the pacing only and records no hardware
number. The Windows procedure stays separate until the Linux pass is complete.

Not reproducible without devices, so these remain manual hardware checks:

* a real PortAudio/CoreAudio/WASAPI stream surviving an OS-level device
  disappearance (USB unplug, Bluetooth profile switch, PulseAudio/PipeWire
  server restart);
* the reopen actually reattaching to a device whose PortAudio index changed;
* VB-CABLE on Windows 11 (virtual mic playback and capture);
* real dropouts while the capture callback is late under load (the release
  `overrun`/`input overflow` status codes).

## Acceptance checks C1-C10

Each check is either verified on this machine (tests or a measured run), or it
needs hardware this container does not have. "Simulated" means the real threads
and queues ran from the simulated microphone; it is not a sound-card test.

| Check | Status | Where it is verified |
|---|---|---|
| C1 Device selection | resolved and tested; physical choice untested | `tests/test_audio.py` (`resolve_input`/`resolve_output`), `scripts/hardware_check.py` records the chosen names |
| C2 Audio continuity | verified in simulation; real dropouts untested | `scripts/ci_sim_call.sh` (frame cadence, zero lost frames), `tests/test_audio_recovery.py` |
| C3 First-word protection | verified in simulation | pre-roll ring in `PttSegmenter` and `vad.pre_roll_ms`; `tests/test_ptt.py`, `tests/test_vad.py` |
| C4 Barge-in | verified (unit + simulated live) | `_on_speech_start` -> `_flush_playback` (drops the queued reply and flushes the player, keeping the stream open), generation bump; `tests/test_instant_bypass.py` (flush), `tests/test_pipeline.py` |
| C5 Queue management | verified (bounded queues, drop counters) | `_frame_q` 512 blocks, `_stt_q` 8, `_llm_q` 16, `_tts_q` 32, `frames_dropped`/`utterances_dropped` counters; `tests/test_pipeline.py` |
| C6 Device reconnect | mocked tests pass; real unplug untested | `tests/test_audio_recovery.py` (status errors, backoff, exhaustion), `scripts/hardware_check.py` records close/open cycle |
| C7 Watchdog | verified (unit + simulated live) | `_health_worker` in capture and passthrough modes; `tests/test_audio_recovery.py` |
| C8 Fallback | verified | instant bypass (below), STT rescue model, LLM failure -> transcript, `frames_dropped` instead of silent loss |
| C9 Shutdown | verified (measured releases) | `scripts/bench_rescue_memory.py`: both model references dropped on `close()`; `tests/test_pipeline.py` (bounded `stop()`) |
| C10 Repeated sessions | verified here | pipeline scenario 14 (two calls, one process), `tests/test_instant_bypass.py` (stop after bypass), stress harness runs |

## Instant bypass (raw microphone)

When the AI fails, the fastest useful fallback is to stop being in the way. A
hotkey or socket path routes the capture blocks straight to the output, after
silencing the stale reply, until released:

```bash
aioice run --bypass-key f9                     # hold f9: raw mic -> output
aioice run --bypass-socket /tmp/aivoice-bypass.sock
python -c "from aivoice.ptt import send_command; send_command(\
'/tmp/aivoice-bypass.sock', 'toggle')"
```

While bypassed, frames go to the player and never enter the VAD/STT queues, so
releasing it cannot transcribe minutes of raw audio; the pending capture is
dropped and the segmenter reset. The AI reply is flushed through
`AudioPlayer.flush()`, which drops queued audio but keeps the output stream open
(barge-in uses the same path), so neither an interrupt nor a bypass needs a
device reopen. Counters: `bypass_engaged`, `bypass_released`, `bypass_frames`.

The hotkey needs the optional `pynput` package; without it (or on Wayland) the
socket path is the supported one, and the log says the key is unavailable
instead of silently not arming it.

## Watchdog in passthrough mode

Passthrough used to start no health worker, so losing the device mid-call was
never recovered. It now starts the same watchdog (unless
`recovery.enabled=false`) and `_health_done` is set on every exit path, so
shutdown does not wait on a guess.

See `tests/test_audio_recovery.py` for coverage: healthy/unhealthy states,
reopen, exhaustion, simultaneous capture+playback failure, and watchdog
shutdown/restart/exhaustion.
