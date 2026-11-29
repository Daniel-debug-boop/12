# Architecture

This document explains **why** AIVoice is built the way it is. The short version:
on a 2-core CPU the LLM is 10–40× more expensive than everything else combined,
so the whole design is about (a) never calling it when it is not needed and
(b) overlapping it with synthesis so the user hears audio before generation
finishes.

---

## 1. Data flow

```
┌──────────────────────────────────────────────────────────────────────────┐
│ CAPTURE THREAD (PortAudio callback)                                       │
│   mic ──▶ 512-sample frames @16 kHz ──▶ bounded queue (512 frames)        │
└──────────────────────────────────────────────────────────────────────────┘
                                   │
┌──────────────────────────────────▼───────────────────────────────────────┐
│ VAD THREAD                                                                │
│   silero/energy prob per 32 ms frame ──▶ VadSegmenter state machine      │
│   pre-roll (300 ms) + hysteresis + min_silence (350 ms) + max_utterance  │
│   emits SpeechSegment ──▶ STT queue                                       │
└──────────────────────────────────┬───────────────────────────────────────┘
                                   │
┌──────────────────────────────────▼───────────────────────────────────────┐
│ STT THREAD                                                                │
│   spectral denoise ──▶ faster-whisper tiny int8 (beam 1)                 │
│   glossary.correct_transcript (exact + fuzzy) ──▶ LLM queue              │
└──────────────────────────────────┬───────────────────────────────────────┘
                                   │
┌──────────────────────────────────▼───────────────────────────────────────┐
│ LLM THREAD                                                                │
│   guard.decide()  ── 5 ms budget ──▶ DROP | SKIP_LLM | REWRITE            │
│   if REWRITE:                                                             │
│     glossary.protect()  →  Gemma 3 1B streaming  →  content check         │
│     rewrite: wait for full output; reject low source-word retention       │
│     masks: validate/restore protected terms before emitting               │
│   if TRANSLATE: stream complete clauses to TTS                             │
└──────────────────────────────────┬───────────────────────────────────────┘
                                   │
┌──────────────────────────────────▼───────────────────────────────────────┐
│ TTS THREAD                                                                │
│   Piper per clause ──────▶ AudioPlayer ring buffer ──▶ AI_Virtual_Mic    │
└──────────────────────────────────────────────────────────────────────────┘
```

Every queue is **bounded**. When a queue is full, the oldest item is dropped:
a late sentence is worse than a missing one.

---

## 2. Barge-in (generation counter)

There is a single integer `_gen`. When the user starts speaking:

1. `_gen += 1` under a lock.
2. Playback buffer is cleared (`player.stop()`).
3. TTS queue is drained.

Every `Utterance`, `TextJob` and TTS job carries the generation it was created
with. Any worker that picks up a job with `generation != _gen` discards it. The
LLM also receives `should_stop=lambda: stale(gen)` and breaks out of the token
loop within one token. No cancellation tokens, no asyncio — one integer.

---

## 3. Fast-skip guard (the 5 ms rule)

`aivoice/text/guard.py` decides in **microseconds** whether to call the LLM:

| Condition | Action | Why |
|-----------|--------|-----|
| Empty / noise | `DROP` | nothing to say |
| Pure filler ("um", "uh", "like") | `DROP` | it is not speech |
| < 3 words ("Yeah", "Hold on") | `SKIP_LLM` | rewriting "Yeah" adds nothing |
| Conversational reply ("Got it") | `SKIP_LLM` | must not be treated as filler |
| Already grammatical | `SKIP_LLM` | save 1–6 s of generation |
| Everything else | `REWRITE` | the LLM earns its keep |

`looks_grammatical()` is deliberately **conservative**: every rule is a clear
error signal (missing terminal punctuation, lowercase "i", "i has", doubled
words, agreement errors, dangling prepositions), never a style preference. A
false positive would skip a useful correction, so when in doubt it says "not
grammatical" and the LLM runs.

---

## 4. Clause streaming

`aivoice/text/chunker.py` is a streaming splitter, not a `text.split('.')`:

* Terminal punctuation (`.!?…。！？۔।`) ends a chunk **only** at a word boundary
  and only if it is not part of an abbreviation, decimal or initial.
* Commas/semicolons/colons/em-dashes are clause boundaries once the buffer is
  long enough (`min_chars`).
* The first chunk is allowed to be shorter (`first_min_chars`) so TTS starts
  ~200 ms earlier.
* A hard cap (`hard_max`) bounds the longest chunk.

For translations, a complete clause can reach TTS while the model is still
writing later clauses. Grammar rewrites wait for the full output so source-word
retention can be checked before anything is spoken.

---

## 5. Glossary: masks and fact-loss protection

`aivoice/text/glossary.py` has three layers:

1. **`stt_prompt()`** — a comma-separated list of canonical terms handed to
   Whisper as `initial_prompt`, nudging the decoder toward the right spelling.
2. **`correct_transcript()`** — exact variant replacement, then fuzzy matching
   (`difflib.SequenceMatcher`) against canonical forms with a sliding window.
3. **`protect()` / `restore()`** — every canonical term and every match of a
   `protected_pattern` (prices, times, emails) is replaced with a mask token
   `[[T0]]`. The LLM only ever sees the masks.

If the LLM **drops or mangles a mask**, `apply_llm_output(strict=True)` refuses
the rewrite and returns the corrected transcript verbatim. This is why a price
or a person's name can never silently disappear from your speech.

When masks are present the pipeline **waits for the full LLM output** before
speaking (correctness over latency). When there are none it streams.

---

## 6. Denoise

Default is a **spectral gate** implemented with numpy:

* STFT with a Hann window, 512-sample frames, 256 hop.
* Noise floor estimated from the quietest 20 % of frames (robust when speech
  occupies most of the utterance).
* Per-bin gain with over-subtraction, smoothed across frequency and time.
* DC-blocking high-pass at 80 Hz + optional AGC to −20 dBFS.

**Why not DeepFilterNet by default?** DeepFilterNet 3 pins `numpy<2.0` and pulls
in ~1 GB of torch. `kokoro-onnx >= 0.4.9` requires `numpy>=2.0.2`. They cannot
coexist in one venv. DeepFilterNet is supported as an **external optional
backend** — install it in a separate venv and point `denoise.deepfilter_cmd` at
the binary. `pyrnnoise` is also supported and works with numpy 2.x.

---

## 7. TTS: Piper by default; Kokoro as an explicit optional backend

**Piper medium is the default backend.** Measured on a 2-vCPU container, a
4.1 s sentence synthesizes in ~0.4 s (RTF ~0.1), roughly 10× faster than Kokoro,
so synthesis stops being the turn's bottleneck. The default downloader fetches
the 63 MB voice (`models/piper/en_US-lessac-medium.onnx`). If that voice or the
`piper-tts` package is missing, startup reports the missing Piper dependency;
it never silently switches to the slower Kokoro backend.

Kokoro remains available as an explicit opt-in (`tts.backend: kokoro`) for its
alternate voices. Install the optional dependency with `pip install -e
'.[kokoro]'` and download its models using `aivoice download --only kokoro`. On
this machine (AMD EPYC 7763, AVX2, no VNNI) its graphs measure:

| Graph | One 60-token pass |
|-------|-------------------|
| `kokoro-v1.0.int8.onnx` | 5.9 s |
| `kokoro-v1.0.onnx` (fp32) | 2.9 s |

The int8 graph uses `ConvInteger`, which ONNX Runtime implements poorly on
x86 CPUs without VNNI. **fp32 is 2× faster and sounds better**, so switching to
int8 is *not* a latency fix. If your CPU has VNNI (Ice Lake+, Zen 4+), switch
`tts.model_path` to the int8 file. Kokoro's ONNX session is pinned with
`tts.n_threads` (default 1) so it does not oversubscribe small CPUs.

Because synthesis is RTF ~0.1 with Piper, the pipeline feeds TTS **one clause
at a time** and starts playing the first clause immediately.

---

## 8. Zero-shot voice cloning (optional)

Great voice cloning (OpenVoice V2, Chatterbox, F5-TTS) lives in PyTorch and
would triple the footprint, so it is not bundled. Instead there is a `command`
TTS backend:

```yaml
tts:
  backend: command
  command: ["python", "clone.py", "--text", "{text}", "--out", "{out}",
            "--ref", "{ref}", "--cache", "{cache}", "--lang", "{lang}"]
  voice_ref: voices/reference.wav     # ~10 s of your voice
  embedding_cache: voices/embedding.pth
```

The command must write a WAV to `{out}`. `{cache}` is where you keep the
pre-computed speaker embedding so live inference does not re-analyse the
reference clip on every sentence (<100 ms instead of seconds). Everything else
in the pipeline (chunker, guard, barge-in, metrics) works unchanged.

---

## 9. Push-to-talk

`aivoice/ptt.py` implements `PttSegmenter`, a drop-in replacement for
`VadSegmenter` with the same `feed()`/`flush()`/`set_min_silence_ms()` API:

* While idle it keeps a 300 ms pre-roll ring buffer, so the first phoneme is
  never clipped.
* `press()` starts recording from the pre-roll; `release()` returns the segment
  immediately.
* It ignores `min_silence_ms` entirely — you control the boundary.

Three trigger sources: Unix socket, raw stdin, global key via `pynput`.

---

## 10. Auto-profiles

`aivoice/autoprofile.py` maps the focused window to a small set of settings:

| Window | Profile | Key changes |
|--------|---------|-------------|
| Discord | `discord` | `llm.enabled=false`, `min_silence_ms=260` |
| Zoom / Meet | `zoom`/`meet` | keep the LLM (correctness) |
| Steam / game | `game` | `llm.enabled=false`, `denoise.strength=0.85` |
| Browser | `browser` | default |
| Unknown | `balanced` | defaults |

The watcher polls every 2 s (xdotool / hyprctl / wmctrl / pygetwindow /
win32gui / osascript) and only touches allow-listed keys.

---

## 11. Status cues

`aivoice/cue.py` renders a single-line terminal status (`○ idle`, `● listening`,
`◐ processing`, `▶ speaking`, `✕ error`) on stderr (TTY only) and optionally
fires `notify-send` toasts. The pipeline drives it from a dedicated thread so no
stage blocks on I/O.

---

## 12. Metrics

`aivoice/metrics.py` keeps bounded reservoirs per stage, computes
p50/p95/min/max/mean, and appends one JSON line per sample to
`runtime.metrics_jsonl`:

```json
{"ts": 1795846400.1, "stage": "stt_ms", "ms": 1216.9}
```

Stages recorded: `denoise_ms`, `stt_ms`, `stt_rtf`, `guard_ms`, `guard_us`,
`llm_first_token_ms`, `llm_ms`, `tts_ms`, `tts_audio_s`, `e2e_first_audio_ms`,
and counters `llm_skipped`.

---

## 13. Model download integrity

`aivoice/download.py` downloads atomically (`.part` → rename) with HTTP Range
resume, size checks on every file and SHA-256 on every model. Hashes are
hard-coded, so a compromised mirror is rejected. `aivoice doctor` re-verifies.

---

## 14. Threading model

Five daemon threads + the PortAudio callback:

| Thread | Blocking work | Backpressure |
|--------|---------------|--------------|
| capture (PortAudio) | device read | drops frames if queue full |
| `aivoice-vad` | VAD prob | drops oldest frame |
| `aivoice-stt` | denoise + whisper | drops utterance |
| `aivoice-llm` | Gemma | drops job |
| `aivoice-tts` | Piper/Kokoro + play | drops clause |
| `aivoice-cue` | status render | none (best effort) |

All models are loaded once in `prepare()` and warmed before capture starts, so
the first real sentence is not penalised by lazy init.
