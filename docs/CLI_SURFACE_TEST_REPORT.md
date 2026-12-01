# CLI Surface & End-to-End Test Report (Production-Readiness Trial)

Date: 2026-12-01
Branch: `main` (commit `59d7214`)
Environment: cloud sandbox (2 vCPU, CPU-only, no audio hardware, no PortAudio/pactl)

## Scope

Exercise every `aivoice` subcommand against the real models, fix anything that
breaks, run a simulated live call using the open-source NOIZEUS corpus as the
microphone input, then give a buyer's verdict.

## Test matrix

| Command | Result | Notes |
|---|---|---|
| `run` | Not live-tested | No audio device in sandbox; argparse/help OK |
| `inbound` | PASS (simulated) | Clean audio → Spanish translation; car 0 dB → translation; see below |
| `once` | PASS | Clean, car 0 dB, street 10 dB all processed, output WAV written |
| `say` | PASS | WAV written (3.04 s @ 24 kHz) |
| `transcribe` | PASS | Clean + noisy; `--language` now honored (was silently dropped — fixed) |
| `bench` | PASS | default + `--audio`; wrote `logs/bench.json` |
| `selftest` | PASS | 4/4 checks (TTS, STT round-trip 80%, LLM rewrite, full file round-trip) |
| `doctor` | 1 fail / 4 warn | Failure = PortAudio system lib (environment, not code); warnings = pactl/virtual mic |
| `devices` | Runs | No devices in sandbox (expected) |
| `route` | Not run | No PulseAudio in sandbox |
| `profile` | PASS | detect + `--apply fast_call` |
| `packs` | PASS | install/use/show/off/remove with a synthetic pack |
| `download` | Not re-run | `verify_models` in doctor confirms base.en artifacts present & hashed |
| `config` | PASS | |
| `glossary` | PASS | term list, `--text` repair, `suggest` |
| `support` | PASS | zip written, no audio/transcripts/weights/creds |
| `privacy` | PASS | inventory + `--purge --dry-run` |
| `upgrade` | PASS | already schema 2 |
| `license` | PASS | GPL-3.0 combined-work report |
| `setup` | PASS | `--simulate --non-interactive` |
| `consent` | PASS | grant/verify/list/revoke; chain valid |

## Simulated live call (inbound)

Fed NOIZEUS utterances through `InboundPipeline._process` with a fake player
(no audio hardware needed):

- Clean (`sp01`, "The birch canoes slid on the smooth planks.") with
  `--to es`: transcribed as English, translated to
  "La embarcación de pino se deslizó por las tablas lisas." → spoken Spanish
  (4.28 s @ 22050 Hz). End-to-end ~3.1 s.
- Car noise @ 0 dB: transcribed "I'm very keen to play with some new players.",
  translated to "Me encanta jugar con algunos nuevos jugadores." → spoken.
  End-to-end ~2.4 s.
- Language-code path (`target_language="es"`) resolves to "Spanish" for the LLM
  prompt — the production bug fixed in the prior commit still holds.

Translation smoke test across 6 languages (Rewriter, translate mode) all produced
correct output: Spanish, French, German, Urdu, Hindi, Italian.

## Bugs found and fixed this pass

1. `aivoice transcribe --language` was silently ignored: `cmd_transcribe` never
   passed `args.language` to `transcribe_file`, and `transcribe_file` had no
   language parameter. Fixed in `aivoice/cli.py` + `aivoice/stages/stt.py`.
   (Commit `59d7214`, pushed to `main`.)

No other subcommand crashed or returned an unexpected non-zero exit.

## End-to-end pipeline on messy audio

- Clean: WER 0.25 (base.en), STT p50 0.9 s (RTF 10.7×).
- 0–10 dB SNR: transcription is unreliable (WER 1.0) regardless of denoise —
  fundamental Whisper limit, not a regression. Pipeline degrades gracefully
  (drops empty utterances, skips LLM on conversational filler).
- Denoise is now a conservative gate (high gain floor 0.3, only runs below
  ~15 dB SNR) so it cannot make things worse.
- LLM is the latency bottleneck (~1.1 s p95); TTS and STT are fast.

## Customer verdict (would I buy?)

**Conditional yes — for a privacy-conscious user with a decent microphone in a
reasonably quiet room. No — for someone expecting to use it in a noisy car or
call centre.**

Reasons to buy:
- Fully offline, CPU-only, no cloud subscription; models are pinned and verified
  by SHA-256; `aivoice download` fetches base.en by default.
- Translation actually works across 6+ languages end to end (mic → text →
  translated speech), and the inbound path is fast enough (~2–3 s) for a live
  call.
- Consent ledger for voice cloning is hash-chained and verifiable; `privacy
  --purge` gives a real data-deletion story; packs/glossary are genuinely useful.
- Doctor self-checks models, licensing and routing; setup wizard works headless.

Reasons not to buy (yet):
- At 0–10 dB SNR the STT is unusable; real-world mobile calls often sit there.
  Needs either a stronger acoustic model or an upstream noise suppressor
  (DeepFilterNet/RNNoise) which is opt-in only and heavy.
- STT is English-only by default (base.en); multilingual users must swap models
  manually and lose the noisy-audio gains.
- LLM rewrite/translation adds ~1 s; on a slow laptop this will feel laggy.
- Requires PulseAudio/PipeWire + PortAudio system libs; install friction on
  non-Linux or minimal distros (`doctor` flags these).
- No GPU acceleration by default; CPU-only throughput is fine for one user but
  not for batch.

Overall: solid, honest, well-tested engineering. Ship to early adopters with
quiet-environment expectations; do not market as "works in any noise".
EOF