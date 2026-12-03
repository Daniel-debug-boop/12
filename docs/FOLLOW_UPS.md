# Follow-ups ranked by value

A prioritised backlog for taking KlangPipe/AIVoice from the current `1.4.1`
release candidate to a durable, sellable, multi-platform product. Items 1-8
are already tracked as owner decisions or hardware blockers in
[`LAUNCH_READINESS.md`](LAUNCH_READINESS.md); this document adds the engineering
and product follow-ups that are *not* yet discussed there, including genuinely
new ideas. Ordering is by **expected value per unit effort** (impact on users,
revenue or support cost, divided by engineering cost and risk), highest first.

Legend: **V** = value (1-5), **E** = effort (1-5, 1 = days, 5 = months),
**Risk** = what could go wrong if we get it wrong.

---

## Tier 1 — Ship-blocking / revenue-blocking (do these first)

### 1. Cut the `v1.4.1` tag and publish to PyPI (V5 E1)
Nothing is installable until an annotated tag exists (`git tag -a v1.4.1`).
PyPI trusted publisher + `PUBLISH_TO_PYPI=true`. Already documented in
`LAUNCH_READINESS.md` §2/§3. **Owner action, one command + account setup.**

### 2. Decide the GPL / Piper position (V5 E1-5)
`piper-tts` is GPL-3.0-or-later and is linked into every artifact. Blocks any
proprietary sale until option A/B/C is chosen. **Owner + counsel.** If option C
(Kokoro), needs the latency re-benchmark already scaffolded in BENCHMARK.md.

### 3. Real Windows 11 hardware validation (V4 E2)
`aivoice/audio/windows_io.py` + `tests/test_windows_io.py` exist but are
unverified on hardware. The free h2.nexus tier was tried and cannot close it: it
only offers Windows Server 2012 R2 (not Windows 11) as a browser VNC desktop
with no audio devices, and the VNC canvas cannot be driven non-interactively;
see `docs/WINDOWS.md`. Either (a) borrow/rent a Windows 11 machine, install
VB-CABLE, run `aivoice run --profile fast_call` for 30 min, record results in
`docs/WINDOWS.md`; or (b) explicitly market "Linux/WSL2 only virtual mic" and
remove the native-Windows claim. Ambiguity here generates support tickets.
*New idea:* create and publish a community validation template
(`docs/WINDOWS_VALIDATION.md`, to be written) so users can submit results via PR,
building a hardware matrix for free.

### 4. Real multilingual corpus + WER numbers (V4 E3)
Current proof uses Piper-synthesised audio for Spanish/Urdu. Need real human
recordings (≥3 speakers per language, ≥100 utterances) and published WER per
language/model in `docs/DISCORD_VOICE_PROOF.md`. **New idea:** crowdsourced
corpus via a small web form (record 10 phrases, download as WAV) — cheap,
doubles as marketing.

### 5. Mid-run audio device reconnect (V4 E3)
A device that disappears mid-run ends the run; only the initial open is
retried (`aivoice/audio/reconnect.py`). **New idea:** add a `--pass-through-on-failure`
flag that, on unrecoverable device loss, switches the virtual mic to
pass-through (raw mic) instead of silence, so the call keeps going. Safer default
than dying mid-meeting.

---

## Tier 2 — High value, moderate effort

### 6. Field-tuned defaults with a real call (V4 E2)
VAD endpointing, clause pacing, speaker-timbre thresholds are engineering
starting points with no recorded live session. Ship a `aivoice calibrate`
command that runs a 60 s guided exercise (speak, pause, shout, whisper) and
writes tuned values to the user's config with a diff. *New idea:* upload
anonymised calibration summaries (opt-in) to build a population prior for
defaults.

### 7. Adaptive quality / CPU-load management (V4 E3)
On 2 vCPU tiers the pipeline occasionally exceeds the 2.5 s budget. Add a
runtime governor: monitor per-stage p95 over a rolling window; if over budget,
degrade gracefully (smaller Whisper model, shorter LLM context, coarser denoise)
and emit a metric + one-time warning. Restore quality when headroom returns.
Keeps the product usable on low-end hardware without manual tuning.

### 8. Graceful degradation + watchdog (V4 E2)
If STT or LLM fails mid-turn, currently the turn is lost. Add: (a) pass-through
of the raw transcript when rewrite fails; (b) a watchdog process that restarts
the pipeline on crash with exponential backoff and a user-visible toast; (c) a
`--safe-mode` that disables LLM entirely. *New idea:* "bypass" hotkey (F9)
that instantly routes raw mic to virtual mic for 30 s — escape hatch for any
failure.

### 9. First-run wizard improvements (V3 E2)
`aivoice setup --simulate --non-interactive` exists for headless boxes, but
interactive first-run has no mic test, no device preview, no sample playback.
Add a 3-step wizard: pick mic → pick virtual mic → speak a test phrase → hear
cleaned output. Reduces "it doesn't work" support load dramatically.

### 10. Hotkeys and tray app (V3 E3)
No global hotkeys today. Add: mute toggle, bypass, profile switch, "repeat last
phrase". *New idea:* a minimal system-tray icon (PyQt/Tk-free, using
`pystray`) showing state + last WER; click to open metrics. Keeps the product
"present" without a terminal.

### 11. Plugin / extension API (V3 E4)
A documented hook surface (`aivoice/plugins/`) for custom denoisers, STT
backends, LLM prompts, TTS engines. Enables community contributions and
enterprise customisation without forking. *New idea:* a "glossary pack" format
(`.aivoice-glossary`) that can be shared/imported — turns glossary curation
into a community asset.

---

## Tier 3 — Medium value, medium effort

### 12. More languages and voices (V3 E2)
Beyond Spanish/Urdu: French, German, Portuguese, Hindi, Arabic. Each needs
(a) a Piper voice entry in `download.py`, (b) a Whisper language code, (c) a
glossary term set, (d) a WER row. *New idea:* language packs as downloadable
modules so the base install stays small; `aivoice download --pack fr`.

### 13. Code-switching / mixed-language turns (V3 E4)
Real speakers switch languages mid-sentence. Whisper handles this poorly with a
single `--language`. Add: auto-detect per-segment language, route each segment
to the right STT model, keep one transcript. Hard but high value for
international users.

### 14. OBS / Stream Deck / Discord bot integrations (V3 E3)
Virtual mic already works with OBS, but no native integration. *New idea:*
- OBS plugin that exposes per-stage metrics as text sources.
- Stream Deck actions for mute/bypass/profile.
- Discord bot that joins a voice channel and runs the pipeline server-side
  (requires a hosted worker; conflicts with "no cloud" positioning — decide
  before building).

### 15. Metrics dashboard (local web UI) (V3 E3)
Prometheus text on `127.0.0.1:9109` exists but needs Grafana. Ship a tiny
built-in dashboard (`aivoice dashboard` → opens browser to a local page) with
latency sparklines, WER trend, device health. *New idea:* export a one-page
HTML report (`aivoice report --last 7d`) for sharing with support.

### 16. Encrypted transcript storage (V3 E2)
Transcripts and saved audio are plaintext on disk. Add optional at-rest
encryption (age/libsodium) keyed to a user passphrase, with `aivoice privacy
--decrypt` for export. Matters for enterprise/healthcare buyers.

### 17. Auto-update mechanism (V3 E3)
No update path today. Add: check GitHub releases on startup (opt-in, cached 24 h),
notify, download new wheel, verify attestation, prompt to install. *New idea:*
delta updates (only changed files) to keep downloads small.

### 18. Threat model + security doc (V2 E2)
`SECURITY.md` exists but no threat model. Document: audio never leaves machine,
model download integrity (SHA-256), consent ledger, no telemetry, attack
surface (local sockets, file paths). Helps enterprise security review.

---

## Tier 4 — Nice to have / future bets

### 19. Voice cloning for personalised TTS (V2 E5)
Let users clone their own voice for the output (XTTS/Coqui). High wow factor
but adds GPU requirement and licensing complexity. Defer until core is stable.

### 20. Emotion / style transfer (V2 E4)
Preserve the speaker's prosody/emotion in the synthesised output. Research-grade;
not production-ready. Track as R&D.

### 21. Meeting summary + action items (V2 E3)
Post-call: extract transcript, run LLM to produce summary + action items, save
as Markdown. *New idea:* integrate with Obsidian/Notion via local file drop
(no cloud). Useful but scope-creepy; keep as optional `aivoice summarise`.

### 22. Voice notes → text file (V2 E2)
A simpler sibling product: record a voice memo, get a cleaned transcript file.
Reuses 90% of the pipeline. Could be a separate CLI subcommand `aivoice note`.

### 23. Energy-efficient / laptop mode (V2 E2)
Reduce CPU usage on battery: lower sample rate, smaller models, longer VAD
silence. Auto-detect AC vs battery on Linux (`/sys/class/power_supply`).

### 24. Accessibility: live captions (V2 E3)
Render the transcript as a floating caption window for the hearing-impaired
user themselves (not just the call). Reuses STT; needs a small always-on-top
Tk/Qt window.

### 25. Stereo / multi-channel support (V2 E4)
Currently mono 16 kHz. Stereo input for better denoise, multi-mic arrays.
Large change to audio core; defer.

### 26. SIP / VoIP protocol integration (V1 E5)
Register as a SIP endpoint instead of a virtual mic. Enterprise telephony.
Out of scope for v1.x; revisit if enterprise demand appears.

### 27. Cloud sync of glossary/settings (V1 E3)
Conflicts with "no cloud" positioning. If done, must be E2E encrypted and
opt-in. Defer.

### 28. Community glossary packs marketplace (V1 E4)
Depends on plugin API (#11) and a hosting decision. Defer.

### 29. Benchmark leaderboard (V1 E2)
Public page comparing WER/latency across models/hardware. Marketing value;
needs a stable benchmark harness first (already have `bench_*` scripts).

### 30. Mutation testing + property-based tests (V2 E2)
`hypothesis` for config parsing, glossary application, number preservation.
Catches regressions the example-based tests miss. Cheap to add incrementally.

---

## New ideas not previously discussed (summary)

1. **`aivoice calibrate`** guided tuning command (item 6).
2. **`--pass-through-on-failure`** + bypass hotkey F9 (items 5, 8).
3. **Community Windows validation template** (item 3).
4. **Crowdsourced multilingual corpus** web form (item 4).
5. **Language packs** as downloadable modules (item 12).
6. **Glossary pack** format + sharing (item 11).
7. **OBS text-source metrics** + Stream Deck actions (item 14).
8. **Built-in local dashboard** + HTML report export (item 15).
9. **Delta auto-updates** with attestation verification (item 17).
10. **`aivoice note`** voice-memo subcommand (item 22).
11. **Battery-aware quality governor** (item 23).
12. **Live captions window** for accessibility (item 24).
13. **Anonymised calibration summaries** as population prior (item 6).
14. **Opt-in crash/telemetry reporting** (privacy-preserving, aggregated) —
    currently "no telemetry" is a feature; consider an opt-in aggregate stats
    channel for product decisions.

---

## Suggested execution order for the next 90 days

- **Weeks 1-2:** Items 1, 2 (owner), 3 (Windows validation or claim removal),
  9 (wizard). Cut a `v1.4.1` patch if Windows claim changes.
- **Weeks 3-4:** Items 5, 6, 8 (reliability + calibration + degradation). These
  directly reduce support load and mid-call failures.
- **Weeks 5-6:** Items 4, 7 (corpus + adaptive quality). Improves accuracy
  evidence and low-end usability.
- **Weeks 7-8:** Items 10, 11 (hotkeys/tray + plugin API). Unlocks community.
- **Weeks 9-12:** Items 12, 15, 17 (languages, dashboard, auto-update).

## What we deliberately will NOT do

- No cloud/SaaS pivot: the "audio never leaves the machine" property is the
  core differentiator and a marketing claim; breaking it needs a product
  decision, not an engineering one.
- No GUI rewrite before the CLI is field-validated: a bad GUI on top of an
  unvalidated core just makes failures prettier.
- No new models until the WER harness (#4) exists: otherwise we cannot tell
  whether a change helped.
