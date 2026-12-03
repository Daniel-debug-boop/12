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

See `tests/test_audio_recovery.py` for coverage: healthy/unhealthy states,
reopen, exhaustion, simultaneous capture+playback failure, and watchdog
shutdown/restart/exhaustion.
