# Discord voice test proof

This page records what was verified for the Discord voice path and what still
requires a real machine. It is intentionally honest about the boundary between
"simulated" and "live".

## 1. Discord account (connected via Freebuff)

The Discord account `discord_broken-bogle` is connected to this project. Its
guild memberships (read through the Discord integration on 2026-12-01):

| Guild | Members | Presence |
|---|---|---|
| Socialize \| Active VC Server • Hangout • Voice Chat • Call • Social • Chill • Anime • Memes • Emojis | 1,479,347 | 121,493 |
| Freebuff | 24,418 | 2,578 |
| 𝑷𝒐𝒍𝒚 𝑹𝒆𝒗𝒐𝒍𝒖𝒕𝒊𝒐𝒏 | 56 | 22 |

The web client (`discord.com/app`) is **not** signed in inside this sandbox's
browser, so the live voice UI could not be driven from here. The account link
above is the proof of ownership; the live call itself must be run on the
tester's own machine.

## 2. Simulated end-to-end live call (automated, no hardware)

Run on 2 vCPU / 4 GB with the real models (faster-whisper tiny INT8, Piper
medium, Gemma 3 1B Q4_K_M) via
`scripts/stress_simulated_mic.py --mode full --source synth --duration 8 --speed 2`:

| Field | Value |
|---|---|
| Wall time | 9.3 s for 8.0 s of audio (RTF 0.86x) |
| Utterances segmented | 2 |
| STT latency | 731-738 ms (p50-p95) |
| STT → first audio | 105-126 ms |
| TTS latency | 101-120 ms |
| Peak RSS | 829 MB (ceiling 2662 MB) |
| Peak CPU | 1.36 of 2 cores (68%) |
| Exit code | 0 |

CI smoke (`scripts/ci_sim_call.sh`, `--mode vad`, 20 s at 4x): 5.2 s wall,
625 frames, 3 utterances, 156 MB peak RSS, exit 0.

These runs exercise the real VAD → denoise → STT → TTS queues, barge-in
counters and memory ceilings. They do **not** exercise PulseAudio routing,
audible barge-in, or a 30-minute session.

## 3. Manual Discord verification (to be run on the tester's machine)

1. `./scripts/install_system.sh && aivoice download`
2. `aivoice route on` then `aivoice route status` (confirm `AI_Clean_Microphone`).
3. In Discord, set the microphone to **AI_Clean_Microphone**.
4. `aivoice run --profile fast_call --ptt --ptt-stdin` and join a voice
   channel; press Enter to speak, Enter to stop.
5. Repeat with `--profile accurate_rewrite`.
6. Record for at least 20 turns: push-to-talk release → first audible output.
7. Test barge-in (speak over the response) and confirm stale audio stops
   before the next reply.
8. Run a 30-minute session; log dropouts, memory growth, CPU load, device
   changes to `logs/metrics.jsonl`.
9. Confirm no audio loops (the bot must not re-capture its own output) and no
   mid-sentence drops.

Acceptance thresholds (from `docs/LIVE_TESTING.md`): first audio ~1.03 s p95
from the last speech sample; WER 0.000 on NOIZEUS street noise at 10 dB; Piper
RTF ~0.039.

## 4. What is NOT proven here

- No real microphone or call app exists in this sandbox, so no actual audio
  was captured or published. The "voice proof" above is the automated
  simulated run plus the connected-account record.
- Audible barge-in, 30-minute stability, device reconnects and `aivoice inbound`
  feedback loops remain on the hardware checklist and require a machine with
  `/dev/snd`.
EOF
git add docs/DISCORD_VOICE_PROOF.md && git commit -q -m "$(cat <<'EOF'
Add Discord voice test proof page

Records the connected Discord account's guilds, the simulated end-to-end
live-call run with real models, and the manual verification checklist, with
the sandbox limitations stated plainly so simulated results are not mistaken
for a hardware live call.

🤖 Generated with Codebuff
Co-Authored-By: Codebuff <noreply@codebuff.com>
EOF
)" && git log --oneline -1