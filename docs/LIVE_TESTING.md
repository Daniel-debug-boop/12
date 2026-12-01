# Live voice test guide

This checklist is for testing AIVoice with a local microphone and a social voice
application such as Discord. It does not configure billing, account services,
or license enforcement.

## What is already verified, and what still needs hardware

Verified without a sound card, by the simulated-microphone harness on
2 vCPU / 4 GB (see `docs/SIMULATED_MIC.md` for numbers):

- the real VAD → denoise → STT → TTS threads, queues and barge-in counters;
- end-of-turn latency (~1.03 s p95 from the last speech sample, including the
  350 ms endpointing window) and WER on real NOIZEUS audio;
- memory ceilings, admission control and guard behaviour under concurrency;
- `aivoice setup --non-interactive --skip-llm`, `aivoice upgrade` and
  `aivoice consent list` on a clean `$HOME`.

Still unverified here, and why:

- **PulseAudio routing** (`aivoice route on`, `AI_Clean_Microphone`): this host
  has no `/dev/snd` and no PulseAudio/PipeWire server.
- **Audible barge-in** and a 30-minute live session: no microphone, no call app.
- **`aivoice inbound` feedback loop**: needs two real audio endpoints.
- **Distro packages / AppImage / Flatpak**: none are built or shipped yet;
  installation is the source installer and the container image.

A first-run install without the Gemma weights will report the LLM backend as
failed. That is expected: run `aivoice download --accept-model-terms` for it, or
`aivoice setup --non-interactive --skip-llm` to configure a fast-call-only
install.

## Before the session

1. Use a Linux machine with PulseAudio or PipeWire and a working physical
   microphone.
2. Install the system and Python dependencies, then download the models:

   ```bash
   ./scripts/install_system.sh
   aivoice download
   ```

3. Check devices, models, and audio routing:

   ```bash
   aivoice doctor
   aivoice route on
   aivoice route status
   ```

4. In the social app, select **AI_Clean_Microphone** as the microphone. Keep
   the physical microphone as AIVoice's capture input; do not select the
   virtual microphone as AIVoice's own input.

## Low-latency Discord session

Start with the explicit fast-call profile so results do not depend on window
detection:

```bash
aivoice run --profile fast_call --ptt --ptt-stdin
```

Press Enter to begin speaking and press Enter again to finish. This profile
keeps Piper on the fast path and disables LLM correction. For corrected speech,
compare with the accurate-rewrite profile:

```bash
aivoice run --profile accurate_rewrite --ptt --ptt-stdin
```

Accurate-rewrite mode may improve grammar, but adds model latency. Do not enable
speaker-timbre conversion for the first live comparison. A configured
persistent worker loads during warmup; its per-clause conversion still adds
latency. Record those results separately from the Piper baseline.

## Acceptance checklist

- Confirm the selected input and output devices after reconnecting a headset or
  restarting the social app.
- Run `aivoice doctor` with `inbound.enabled: true` before testing inbound
  translation; resolve any same-sink feedback warning by selecting a separate
  headphone sink.
- Test short replies, questions, commas, ellipses, and emphatic speech.
- Confirm words are not clipped at the beginning or end of push-to-talk turns.
- Test barge-in and verify stale audio stops before the next response.
- Run a 30-minute session; note audio dropouts, memory growth, CPU load, and
  device changes.
- Record time from push-to-talk release to first audible output for at least 20
  turns. Keep separate results for Discord and balanced profiles.
- Ask each participant for permission before recording, retaining, or sharing
  their audio or transcripts. Keep optional transcript/WAV saving disabled
  unless the tester has agreed to it.

Metrics are written to the configured local JSONL file (default:
`logs/metrics.jsonl`). Review that file locally and remove it when it is no
longer needed. Initial model downloads contact the configured model hosts;
inference uses the local models unless a custom external TTS command is
configured.


## Simulated live-call runs (no hardware)

When no microphone or call app is available, the real pipeline threads can be
driven from a synthetic or WAV source via
[`scripts/stress_simulated_mic.py`](../scripts/stress_simulated_mic.py). These runs
exercise the same VAD → denoise → STT → TTS queues and barge-in counters as a
live call, and are what CI runs on every push.

### CI smoke (`scripts/ci_sim_call.sh`)

```bash
./scripts/ci_sim_call.sh            # 20 s of synthetic audio at 4x
```

Measured on this repository (2 vCPU / 4 GB, `--mode vad`, `--source synth`,
`--duration 20`, `--speed 4`):

| Field | Value |
|---|---|
| Wall time | 5.2 s (RTF 3.81x) |
| Utterances segmented | 3 |
| Processed frames | 625 |
| Peak RSS | 156 MB (ceiling 2048 MB) |
| Exit code | 0 |

### Longer soak

```bash
python scripts/stress_simulated_mic.py --mode vad --speed 8 --duration 300
```

Recommended before a release: run at least one `--mode full` pass against the
NOIZEUS corpus (`--fetch-noizeus`) and confirm WER, first-audio latency and the
RSS ceiling match [`docs/SIMULATED_MIC.md`](SIMULATED_MIC.md). Record the run's
JSON report path in the release notes so the numbers are reproducible.

### Full-mode run (real models, 2026-12-01)

Command: `python scripts/stress_simulated_mic.py --mode full --source synth --duration 8 --speed 2`
(2 vCPU / 4 GB, faster-whisper tiny INT8, Piper medium, Gemma 3 1B Q4_K_M):

| Field | Value |
|---|---|
| Wall time | 9.3 s for 8.0 s of audio (RTF 0.86x) |
| Utterances segmented | 2 (STT done, guard skipped the rewrite) |
| STT latency | 731-738 ms p50-p95 |
| STT→first audio | 105-126 ms |
| TTS latency | 101-120 ms |
| Peak RSS | 829 MB (ceiling 2662 MB) |
| Peak CPU | 1.36 of 2 cores (68%) |
| Exit code | 0 |

This is a **simulated** live call (synthetic audio, no PulseAudio, no real
microphone or call app). It proves the real model threads, queues, barge-in
counters and memory ceilings run end to end without hardware. It does **not**
prove audible barge-in, device routing, or a 30-minute session; those remain
on the hardware checklist above and require a machine with `/dev/snd`.

### What the simulator does *not* cover

It cannot exercise PulseAudio routing, audible barge-in, 30-minute sessions,
device reconnects, or `aivoice inbound` feedback loops. Those remain on the
hardware checklist above.


## Report a reproducible issue

Include the operating system, CPU model/core allocation, audio backend, selected
profile, model names, and a short description of the failure. Share timing
metrics or audio samples only with the speakers' consent. Do not include
credentials, private conversations, or reference voice clips without permission.
