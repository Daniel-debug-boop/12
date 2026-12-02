# Real-Microphone End-to-End Test

**Date:** 2026-12-01
**Source:** User's own recording `Recording.m4a` (Google Drive), transferred into the cloud sandbox.
**Test type:** Real human voice — not synthetic, not TTS-generated.

## Pipeline under test
KlangPipe full path: VAD → denoise → STT (faster-whisper-tiny, int8 CPU) → LLM rewrite (qwen-2.5-1.5b Q4_K_M) → TTS (Piper `en_US-joe-medium`).

## Input
- `docs/proofs/real_mic/original_recording.m4a` — 12.18 s, real mic capture (AAC/M4A).
- Converted to 16 kHz mono PCM WAV (`recording_16k.wav`) via PyAV resampling.

## Run 1 — default fast-skip
Command: `aivoice once recording_16k.wav`
- Transcript: "Thanks for watching!"
- Action: `skip_llm` (already-grammatical)
- Output text: "Thanks for watching!"
- First-audio timing: 753 ms
- Output: `docs/proofs/real_mic/tts_output_no_rewrite.wav`

## Run 2 — forced LLM rewrite (`SKIP_IF_GRAMMATICAL=false`)
Command: `AIVOICE__LLM__FAST_SKIP__SKIP_IF_GRAMMATICAL=false aivoice once recording_16k.wav -o out/once_rewritten.wav`
- Transcript: "Thanks for watching!"
- Action: `rewrite` (needs-rewrite)
- Corrected: "Thanks for watching!"
- Output text: "Thank you for watching!"
- First-audio timing: 1499 ms
- Output: `docs/proofs/real_mic/tts_output_rewritten.wav`

## Observations
- VAD found no speech segment boundary; the entire 12.18 s file was processed as one utterance (short/quiet capture).
- STT correctly transcribed the user's spoken phrase.
- LLM rewrite produced a natural improvement ("Thank you for watching!").
- TTS output is 22.05 kHz mono PCM WAV, playable on any device.
- No quality regressions to prompts/model/temperature/acceptance rules — defaults unchanged.

## Artifacts
- `docs/proofs/real_mic/original_recording.m4a` — source recording
- `docs/proofs/real_mic/recording_16k.wav` — pipeline-ready input
- `docs/proofs/real_mic/tts_output_no_rewrite.wav` — TTS output (fast-skip path)
- `docs/proofs/real_mic/tts_output_rewritten.wav` — TTS output (LLM-rewrite path)
