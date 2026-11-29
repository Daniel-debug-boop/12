# Live voice test guide

This checklist is for testing AIVoice with a local microphone and a social voice
application such as Discord. It does not configure billing, account services,
or license enforcement.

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

## Report a reproducible issue

Include the operating system, CPU model/core allocation, audio backend, selected
profile, model names, and a short description of the failure. Share timing
metrics or audio samples only with the speakers' consent. Do not include
credentials, private conversations, or reference voice clips without permission.
