# AIVoice — Real-time CPU Voice Pipeline

**Physical mic → denoise → STT → grammar/translate → TTS → virtual microphone (`AI_Clean_Mic`)**

Works with Zoom, Discord, Meet, Waydroid, Chrome, Steam voice chat — any app that can select a microphone.

```
┌─────────┐    ┌──────────┐    ┌──────────┐    ┌──────────┐    ┌──────────┐    ┌───────────┐
│  Mic    │───▶│ Denoise  │───▶│  STT     │───▶│  Guard   │───▶│   LLM    │───▶│   TTS     │───▶ AI_Clean_Mic
│ (16 kHz)│    │ spectral │    │Whisper   │    │ fast-skip│    │ Gemma 3  │    │ Piper     │
└─────────┘    └──────────┘    └──────────┘    └──────────┘    └──────────┘    └───────────┘
                                                                         ▲
                                                                         │
                                                            Glossary pins names/prices/times
```

**No GPU needed.** Runs entirely on CPU (tested on 2 vCPU / 7 GB RAM). Real model footprint ~1.24 GB.

---

## Quick Start (Linux)

```bash
# 1. System deps (Ubuntu/Debian)
sudo apt update && sudo apt install -y \
  python3.12 python3.12-venv portaudio19-dev ffmpeg \
  pulseaudio pulseaudio-utils alsa-utils libsndfile1 \
  espeak-ng sox build-essential cmake

# 2. Python venv + deps
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .

# 3. Build llama-cpp-python (5–20 min on CPU)
CMAKE_ARGS="-DGGML_NATIVE=ON" MAKEFLAGS="-j$(nproc)" \
  pip install --no-cache-dir llama-cpp-python==0.3.38

# 4. Download models (~1.24 GB)
python -m aivoice download

# 5. Create virtual mic (PulseAudio/PipeWire)
bash scripts/virtual_mic.sh on
# → Select "AI_Clean_Microphone" in Zoom/Discord/Meet/Waydroid

# 6. Run
aivoice run
```

Or use the one-shot installer:

```bash
./scripts/install_system.sh
```

---

## Key Features

| Feature | Description |
|---------|-------------|
| **Denoise** | Built-in spectral gate (works with numpy 2.x). Optional: pyrnnoise, DeepFilterNet 3. |
| **STT** | faster-whisper tiny INT8 (beam=1) — ~1.3 s / 3 s audio on 2 vCPU. |
| **Guard** | **5 ms** decision: drop filler, skip LLM for short/grammatical replies. |
| **LLM** | Gemma 3 1B Instruct Q4_K_M — ~13 tok/s warm; `n_ctx=512`, `n_threads=2`, `max_tokens=32` on 2 vCPU. |
| **TTS** | **Piper** medium ONNX (default) — ~0.4 s / clause (RTF ~0.1). Kokoro fp32 is the fallback voice. |
| **Streaming** | Clause-level chunks → TTS starts while LLM is still generating. |
| **Glossary** | Exact/fuzzy repair + mask/restore so prices/names never disappear. |
| **Barge-in** | Generation counter flushes playback + drops stale LLM tokens in <1 token. |
| **Push-to-talk** | Socket / stdin / global key — exact boundaries, no silence guessing. |
| **Inbound** | Monitor sink → translate foreign speakers into your headphones. |
| **Packs** | Language/accent bundles (Urdu→English, etc.) as signed zip files. |
| **Auto-profile** | Detects Discord/Zoom/Game and auto-tunes latency vs correctness. |
| **Metrics** | Per-stage p50/p95 + JSONL sink for Grafana/Loki. |

---

## Commands

```bash
aivoice run                 # live pipeline (VAD)
aivoice run --ptt           # push-to-talk (Enter/Enter or socket)
aivoice run --ptt --ptt-socket /tmp/ptt.sock  # external hotkey
aivoice inbound             # translate the OTHER person into your headphones
aivoice once in.wav -o out.wav
aivoice say "hello"         # speak into the virtual mic
aivoice bench               # per-stage p50/p95 latency
aivoice selftest            # TTS→STT→LLM→TTS round trip
aivoice doctor              # env / model / audio health
aivoice profile --watch     # auto-detect active app & profile
aivoice packs install pack.zip
aivoice packs use ur-en     # activate a language pack
aivoice download            # fetch models
aivoice config              # print effective config
aivoice glossary --text "i has went to kubernetes"
```

---

## Configuration

Precedence (highest last):

1. Built-in defaults
2. `config/default.yaml`
3. `--config FILE`
4. `AIVOICE__SECTION__KEY=value` env vars
5. `--set section.key=value` CLI overrides

**Common overrides:**

```bash
aivoice run --mode translate --set llm.target_language=Urdu
aivoice run --set tts.voice=am_michael
aivoice run --set vad.min_silence_ms=260 --set llm.enabled=false  # Discord low-latency
AIVOICE__RUNTIME__MODE=translate aivoice run
```

---

## Virtual Microphone (PulseAudio / PipeWire)

```bash
# Create (idempotent)
aivoice route on
# or
bash scripts/virtual_mic.sh on

# Status
aivoice route status

# Make it the system default mic
aivoice route default-on

# Survive reboots
bash scripts/virtual_mic.sh service-install
```

In your app (Zoom, Discord, Meet, Waydroid, Chrome): **select "AI_Clean_Microphone"**.

---

## Latency (measured on 2 vCPU, 3.2 GHz, no GPU)

| Stage | p50 | p95 | Notes |
|-------|-----|-----|-------|
| Denoise (spectral) | 1 ms | 2 ms | negligible |
| STT (Whisper tiny int8) | 1.2 s | 1.4 s | 3 s audio → 1.3 s |
| Guard | 0.1 ms | 0.2 ms | fast-skip decision |
| LLM (Gemma 3 1B Q4_K_M) | 1.8 s | 2.0 s | warm short rewrite; `n_ctx=512`, `n_threads=2`, `max_tokens=32` |
| TTS (Piper medium) | 0.4 s | 0.5 s | per clause, RTF ~0.1x — no longer the bottleneck |
| TTS (Kokoro fp32, fallback) | 3.4 s | 4.3 s | per clause, RTF ~1.1x |

**End-to-end perceived latency is lower** because TTS starts on the first clause while the LLM is still generating the rest. With Piper, synthesis adds only ~0.4 s per clause instead of ~4 s.

**Honest CPU caveat:** On 2 vCPU the LLM remains the dominant cost (~1.8–2.0 s measured) for turns that need a rewrite. See [`docs/BENCHMARK.md`](docs/BENCHMARK.md) for the full 2-vCPU run and end-to-end estimates. Push-to-talk, the fast-skip guard, and `llm.n_ctx=512`/`max_tokens=32` cut short replies to roughly 1–2 s. The Kokoro int8 graph is **not** a fix here: on CPUs without VNNI it measures ~2.5× slower than fp32, which is why Piper is the default and fp32 Kokoro is the fallback.

---

## Glossary (protects facts end-to-end)

```json
{
  "terms": [
    { "canonical": "Kubernetes", "variants": ["cooper netties", "k8s"] }
  ],
  "protected_patterns": [
    "\\b(?:USD|INR)\\s?\\d[\\d,]*\\b",
    "\\b\\d{1,2}:\\d{2}\\b"
  ]
}
```

1. `stt_prompt` biases Whisper toward canonical spellings.
2. `correct_transcript` repairs near-misses (exact + fuzzy).
3. `protect` masks facts as `[[T0]]` before the LLM; `restore` puts them back. If the LLM drops a mask, the rewrite is **rejected** and the corrected transcript is spoken instead — a price or name **never silently disappears**.

---

## Push-to-Talk (exact boundaries)

```bash
# Built-in: Enter = start, Enter = stop
aivoice run --ptt --ptt-stdin

# Unix socket: `echo down | nc -U /tmp/ptt.sock`
aivoice run --ptt --ptt-socket /tmp/ptt.sock

# Global hotkey (needs pynput): press Space
aivoice run --ptt --ptt-key space
```

No silence detection = no clipping mid-sentence. The moment you release, the utterance is finalised and the pipeline fires.

---

## Inbound Translation (other person → your headphones)

```bash
aivoice inbound --to Urdu
```

Captures the **monitor of your default sink** (what you hear via PulseAudio/PipeWire `default.monitor`), transcribes, translates when the detected language differs from the target, and speaks the result to your headphones. Denoise is off by default for speed and the synthesized translation uses the fast Piper voice. Use a headphone output that is different from the monitored sink, otherwise the translation is captured again and loops.

---

## Language Packs

```bash
aivoice packs install ./ur-en.zip
aivoice packs use ur-en
aivoice packs list
```

A pack is a zip containing `pack.json` + optional `glossary.json`. Only allow-listed config keys may change.

---

## Zero-Shot Voice Cloning (command backend)

The TTS stage can delegate to *any* external cloner. Set `tts.backend: command`
and give it an argv template; tokens `{text} {out} {ref} {cache} {lang} {voice}`
are substituted per clause. The command must write a WAV to `{out}`.

```yaml
tts:
  backend: command
  voice_ref: voices/reference.wav        # ~10 s clip of the speaker to clone
  embedding_cache: voices/openvoice/se.pt
  command:
    - examples/cloner_openvoice2.py
    - --text {text}
    - --out {out}
    - --ref {ref}
    - --cache {cache}
    - --repo /opt/OpenVoice
    - --config /opt/OpenVoice/config/openvoice_v2/openvoice_v2_config.json
    - --ckpt /opt/checkpoints/tone_color_converter_v2.pth
```

`config/clone.example.yaml` ships this block ready to use:

```bash
aivoice run --config config/clone.example.yaml
```

`examples/cloner_openvoice2.py` is a complete working backend built on OpenVoice
V2 (tone-color conversion over an espeak-ng base TTS; swap in MeloTTS/ChatTTS via
`--base-command`). The reference speaker's embedding is extracted once and cached
in `{cache}`, then reused on every clause so only the tone-colour conversion runs
per turn. Drop an existing OpenVoice `.pt` embedding at that path to skip
extraction entirely. The same contract works for F5-TTS, Chatterbox, OpenVoice,
etc. — the only requirement is *WAV out on `{out}`*.

### Piper vs Kokoro

Piper is the default because it is ~10× faster (RTF ~0.1). The tradeoffs are
real: Kokoro has richer breath/pitch inflection, one `voices-v1.0.bin` holding
dozens of voices, and cleaner text normalization. Those are not dealbreakers for
a 2-core virtual mic, especially once OpenVoice cloning replaces the stock
voice. To recover some expressiveness with Piper, tune
`tts.piper_noise_w_scale` (phoneme-timing variation; 0.8 default, try 0.9–1.0)
and `tts.piper_noise_scale`. Switch back with `--set tts.backend=kokoro`, which
keeps all Kokoro voices and voice-mixing available.

---

## Project Structure

```
aivoice/
├── __main__.py          # entry point
├── cli.py               # all subcommands
├── config.py            # dataclass config + YAML/env/CLI merge
├── download.py          # resumable checksum-verified downloader
├── pipeline.py          # orchestration (threads, queues, barge-in)
├── cue.py               # terminal status line + desktop toast
├── ptt.py               # push-to-talk (socket / stdin / pynput)
├── autoprofile.py       # active-window detector + profiles
├── packs.py             # language/accent pack loader
├── inbound.py           # inbound translation loop
├── audio/
│   ├── io.py            # PortAudio capture/playback + Pulse routing
│   ├── vad.py           # Silero ONNX + energy VAD + segmenter
│   └── resample.py      # soxr stream resampler
├── stages/
│   ├── denoise.py       # spectral gate + optional rnnoise/deepfilter
│   ├── stt.py           # faster-whisper wrapper
│   ├── llm.py           # llama-cpp-python (Gemma 3) streaming
│   └── tts.py           # Piper/Kokoro ONNX + command backend (zero-shot)
├── text/
│   ├── chunker.py       # streaming clause/sentence splitter
│   ├── glossary.py      # repair / mask / restore
│   └── guard.py         # 5 ms fast-skip decision
├── metrics.py           # percentiles + counters + JSONL
├── errors.py            # typed exceptions
└── logging_setup.py
scripts/
├── install_system.sh    # one-shot installer
├── virtual_mic.sh       # sink + remap source + systemd unit
├── release.sh           # build sdist + wheel + SHA256SUMS
└── run.sh               # convenience launcher
examples/
└── cloner_openvoice2.py # zero-shot TTS backend for tts.backend: command
config/
├── default.yaml         # all defaults
└── glossary.json        # business terms
tests/
├── test_config.py
├── test_guard.py
├── test_chunker.py
├── test_glossary.py
├── test_metrics.py
└── test_audio.py
Dockerfile / docker-entrypoint.sh   # CPU container, models in /data
models/                  # downloaded artifacts (~1.24 GB)
```

---

## Distribution

Everything user-writable (models, config, glossary, logs, packs) lives in one
*data root*: `$AIVOICE_ROOT` if set, else the source checkout when running from
git, else `~/.aivoice`. Wheel installs therefore never touch `site-packages`
after install; a starter `config/default.yaml` + `glossary.json` are seeded into
the data root on first run.

```bash
# 1) Wheel / sdist
./scripts/release.sh                 # -> dist/aivoice-<ver>.{whl,tar.gz} + SHA256SUMS
pip install dist/aivoice-*.whl
AIVOICE_ROOT=/home/me/voice aivoice download
aivoice run

# 2) Docker (CPU, models baked in by default)
docker build -t aivoice .
docker build --build-arg WITH_MODELS=0 -t aivoice .   # slim: fetch on first start

# host audio for the live pipeline:
docker run --rm -it --device /dev/snd --group-add="$(id -g audio)" \
  -v "/run/user/$(id -u)/pulse:/run/user/$(id -u)/pulse" \
  -e "PULSE_SERVER=unix:/run/user/$(id -u)/pulse/native" \
  -v aivoice-data:/data aivoice
# the named volume persists config, speaker references and logs;
# on the first start the baked-in weights are copied into it once

# headless: WAV in -> processed WAV out (no audio hardware needed)
docker run --rm -v aivoice-data:/data aivoice aivoice once /data/in.wav -o /data/out.wav

# 3) Source tarball
./scripts/release.sh && tar xzf dist/aivoice-<ver>.tar.gz && cd aivoice-*
./scripts/install_system.sh && .venv/bin/aivoice run
```

`llama-cpp-python` (the Gemma 3 grammar stage) is an optional extra — prebuilt
wheels do not cover the `gemma3` architecture, so `scripts/install_system.sh`
and the Dockerfile build it from source (~10–20 min, one-time).

---

## Why These Models?

| Component | Choice | Size | Rationale |
|-----------|--------|------|-----------|
| STT | faster-whisper tiny INT8 | 78 MB | Only 1B model small enough for real-time CPU; supports en/ur/hi. |
| LLM | Gemma 3 1B Instruct Q4_K_M | 806 MB | 1B params fits CPU; instruction-tuned for grammar/translation. |
| TTS | Piper medium ONNX (default) | 63 MB | RTF ~0.1 on CPU; synthesis no longer bottlenecks a turn. |
| TTS (fallback) | Kokoro-82M fp32 ONNX | 354 MB | Better voices; fp32 is **2× faster than int8** on CPUs without VNNI. |
| VAD | Silero v5 int8 ONNX | 0.6 MB | Runs directly on onnxruntime; avoids 900 MB torch. |
| Denoise | Spectral gate (built-in) | 0 KB | No numpy<2 conflict; good enough for office noise. |

---

## Requirements

- **Linux** with PulseAudio or PipeWire (tested on Ubuntu 24.04).
- **Python 3.10–3.13** (3.12 recommended; 3.14 is too new for wheels).
- **2+ CPU cores**, **4+ GB RAM**, **~2 GB disk** for models.
- **No GPU required.**

---

## License

MIT (spdx: `MIT`, declared in `pyproject.toml`).