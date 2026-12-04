<p align="center">
  <img src="docs/assets/hero.svg" alt="Animated isometric AIVoice pipeline: microphone, denoise, Whisper STT, Qwen2.5 rewrite and Piper TTS feeding a virtual microphone" width="100%" />
</p>

<h1 align="center">AIVoice</h1>

<p align="center">
  <b>Real-time voice cleanup, on your CPU, inside the call.</b><br/>
  <sub>Denoise → speech recognition → glossary-pinned wording → synthesis into a virtual microphone.</sub>
</p>

<p align="center">
  <a href="https://github.com/Daniel-debug-boop/KlangPipe/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/Daniel-debug-boop/KlangPipe/actions/workflows/ci.yml/badge.svg" /></a>
  <a href="https://github.com/Daniel-debug-boop/KlangPipe/actions/workflows/e2e.yml"><img alt="Nightly real-model suite" src="https://github.com/Daniel-debug-boop/KlangPipe/actions/workflows/e2e.yml/badge.svg" /></a>
  <img alt="Python 3.10–3.13" src="https://img.shields.io/badge/python-3.10%E2%80%933.13-3776ab?logo=python&logoColor=white" />
  <img alt="Platform Linux" src="https://img.shields.io/badge/platform-linux%20%C2%B7%20macOS%20%C2%B7%20WSL2-0f172a?logo=linux&logoColor=white" />
  <img alt="License MIT" src="https://img.shields.io/badge/license-MIT-22d3ee" />
  <img alt="No GPU" src="https://img.shields.io/badge/GPU-not%20required-34d399" />
</p>

<p align="center">
  <a href="#quick-start">🚀 Quick start</a> ·
  <a href="#how-it-works">🏗️ How it works</a> ·
  <a href="#results">⏱️ Results</a> ·
  <a href="#features">✨ Features</a> ·
  <a href="#commands">🧰 Commands</a> ·
  <a href="#docs">📚 Docs</a>
</p>

> **Project identity:** the repository is **KlangPipe**; the product, Python
> distribution and CLI are **AIVoice** (`aivoice`). The console command, the
> `aivoice` package and the `AIVoice` name in the docs all refer to this project.

---

## 🤔 What is AIVoice? (in plain words)

AIVoice sits **between your microphone and the app you are already in** (Zoom,
Discord, Google Meet, a browser call). It listens to what you say, cleans the
audio, turns it into text, fixes the wording it knows is commercially important
(prices, names, technical terms), optionally rewrites or translates it, and
speaks the result into a **virtual microphone** that the call app selects like
any other input device.

**Nothing leaves your machine.** No cloud, no GPU, no subscription. It runs on
a normal laptop CPU. Your call partner hears the cleaned-up voice, and you can
keep using Zoom/Discord exactly as before.

### Who is it for?

- People who want clearer speech on calls (noise, accents, grammar).
- People who want to translate their voice live into another language.
- People who need prices, product names or technical terms to never get garbled.
- Anyone who wants a "clean mic" without changing their call software.

### What you need

- A Linux computer (Ubuntu tested; macOS/WSL2 also work) with a microphone.
- 2+ CPU cores, 4 GB RAM, ~3 GB free disk (2.0 GB of models).
- **No GPU, no sound card beyond what you already have.**

---

## 🏗️ How it works <a name="how-it-works"></a>

```mermaid
flowchart LR
  A["🎙️ Microphone<br/>16 kHz"] --> B["Spectral gate<br/>~1 ms"]
  B --> C["faster-whisper<br/>base.en INT8"]
  C --> D{"Fast-skip guard<br/>5 ms"}
  D -->|filler / short reply| H["Clause splitter"]
  D --> E["Glossary<br/>repair + mask"]
  E --> F["Qwen2.5-1.5B<br/>rewrite / translate"]
  F --> G["Content check"]
  G --> H
  H --> I["Piper TTS<br/>first clause first"]
  I --> J["Virtual mic<br/>AI_Clean_Mic"]
  G -.->|a fact went missing → speak transcript| H
  E -.->|canonical names & prices restored| G
```

**The glossary is the spine of the design.** It biases speech recognition
toward canonical spellings, repairs near-misses, and masks names/prices/times
as `[[T0]]` before the language model sees them. If the model drops a mask,
the rewrite is rejected and the corrected transcript is spoken instead — a price
or name **never silently disappears**. Every stage is bounded by a timeout and
accepts a barge-in signal that aborts within one token.

**When the AI fails, get out of the way.** Hold a hotkey (or send `down` to the
bypass socket) and the raw microphone goes straight to the output: the stale reply
is flushed without closing the device, captured audio never enters the STT queues,
and releasing the key resumes the AI. Counters: `bypass_engaged`,
`bypass_released`, `bypass_frames`. See
[`docs/AUDIO_RELIABILITY.md`](docs/AUDIO_RELIABILITY.md#instant-bypass-raw-microphone).

| Stage | Default | p50 | p95 |
|---|---|---|---|
| Denoise | spectral gate (numpy 2.x) | 1 ms | 2 ms |
| STT | faster-whisper base.en INT8, beam 2 | 0.9 s | 0.95 s |
| Guard | fast-skip decision | 0.1 ms | 0.2 ms |
| LLM | Qwen2.5-1.5B Instruct Q4_K_M | 1.8 s | 2.0 s |
| TTS | Piper medium ONNX | 0.4 s | 0.5 s |

**Cloud is your machine, not a vendor.** `aivoice cloud-serve` runs the heavy
stages on your Azure/Google VM or any server; a Shadow PC, laptop or phone app
speaking the same JSON forwards voice there and plays the reply, with no models
or GPU in the thin client. The contract, the HTTPS-proxy setup and the measured
loopback turns (2.3–4.5 s wall, 1.9–3.9 s cloud) are in
[`docs/CLOUD.md`](docs/CLOUD.md).

Measured here on the 4 vCPU / 8 GB VM, with an overloaded run and the governor:
first audio p50 1326 ms / p95 1534 ms idle, 5872 / 9017 ms with three busy
threads, +405 ms/turn drift there versus +10.7 ms/turn idle; startup RAM 86 MB,
3.24 GB after load, 2.40 GB after shutdown. Full numbers, caveats and the
installation checks: [`docs/MEASUREMENTS.md`](docs/MEASUREMENTS.md).

Full tables, host-load caveats and deliberate non-changes:
[`docs/BENCHMARK.md`](docs/BENCHMARK.md) · [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) · [`docs/MEASUREMENTS.md`](docs/MEASUREMENTS.md).

---

## ⏱️ Results <a name="results"></a>

These are **recorded measurements**, not targets. Re-run `aivoice bench` and
[`scripts/stress_simulated_mic.py`](scripts/stress_simulated_mic.py) on your own
hardware before quoting them.

### At a glance

| | Measured on 2-vCPU reference | Where it comes from |
|---|---|---|
| **First audio** | 1.03 s p95 from last speech sample to first audio (endpointing included) | [`docs/SIMULATED_MIC.md`](docs/SIMULATED_MIC.md) |
| **Accuracy** | WER 0.000 on NOIZEUS street noise at 10 dB | [`docs/SIMULATED_MIC.md`](docs/SIMULATED_MIC.md) |
| **Synthesis** | Piper RTF 0.039, 148 ms first clause | [`docs/BENCHMARK.md`](docs/BENCHMARK.md) |
| **Memory** | 916 MB peak RSS for a long turn, 2662 MB ceiling on the 4 GB tier | [`docs/SIMULATED_MIC.md`](docs/SIMULATED_MIC.md) |
| **Footprint** | 2.0 GB of models on a mid-tier CPU with the default Piper config (1.4 GB entry, 4.7 GB GPU); `tts.backend=kokoro` swaps Piper's 63 MB for 354 MB (2.3 GB), and a config that disables a stage fetches less | `aivoice doctor` |

### Latency by host (new results)

| Host | STT p50 / p95 | TTS p50 / p95 | LLM p50 / p95 |
|---|---|---|---|
| **Colab T4 (GPU)** | 98 ms / 108 ms | 365 ms / 376 ms | pending one run (see note) |
| **4 vCPU CPU (h2.nexus)** | 826 ms / 856 ms | 157 ms / 162 ms | 1231 ms / 1696 ms |
| **4 vCPU CPU (workspace)** | 924 ms / 974 ms | 168 ms / 175 ms | 1231 ms / 1696 ms |
| **2 vCPU reference** | 0.9 s / 0.95 s | 0.4 s / 0.5 s | 1.8 s / 2.0 s |

> **GPU LLM note:** the installer now fetches a real prebuilt wheel (0.3.38)
> in seconds instead of a 30-minute source build. One Colab run with
> `pip install --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu124 llama-cpp-python==0.3.38`
> then `aivoice bench --repeat 3` fills the T4 LLM cell. CPU LLM is measured at
> 1231 ms p50 / 1696 ms p95 (Qwen2.5-1.5B Q4, llama.cpp 0.3.38).

---

## 🚀 Quick start <a name="quick-start"></a>

One install command and a first-run wizard, no root and no hand-built virtualenv:

```bash
bash scripts/install.sh     # detects prerequisites, installs into ~/.local
aivoice setup               # picks devices, tests TTS + LLM, writes the config
aivoice run --profile fast_call
```

`install.sh` checks `pactl`, a running PipeWire/PulseAudio server, `ffmpeg`,
PortAudio and Python 3.10–3.13. If something is missing it prints the exact
package-manager command for your distribution and stops before changing
anything. It then installs the pinned runtime plus the TTS engine into a private
venv and writes the `aivoice` launcher.

`aivoice setup` is a real wizard: it enumerates capture/playback devices,
prefers `AI_Virtual_Mic` as the output target, synthesizes a test phrase and
rejects silence, makes one real LLM call, then validates and atomically writes
the config. Re-running it is safe and keeps your choices. Full details:
[`docs/SETUP.md`](docs/SETUP.md).

On a machine with no microphone or audio server (CI, containers):

```bash
aivoice setup --simulate --non-interactive
```

### 🛠️ Manual install (developers)

```bash
# system deps (Ubuntu/Debian)
sudo apt update && sudo apt install -y \
  python3.12 python3.12-venv portaudio19-dev ffmpeg \
  pulseaudio pulseaudio-utils alsa-utils libsndfile1 \
  espeak-ng sox build-essential cmake

# python env
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-piper.txt
pip install -e .

# optional: accurate-rewrite mode (5–20 min CPU build, or use the prebuilt wheel)
CMAKE_ARGS="-DGGML_NATIVE=ON" MAKEFLAGS="-j$(nproc)" \
  pip install --no-cache-dir llama-cpp-python==0.3.38

# models (2.0 GB on a mid-tier CPU) and the virtual mic
python -m aivoice download
bash scripts/virtual_mic.sh on
aivoice run --profile fast_call
```

Or use the one-shot installer for the fast path:

```bash
./scripts/install_system.sh
```

### 🧩 LLM engine: no 20-minute compile

`llama-cpp-python` has no glibc wheel on PyPI (sdist only), and the official
prebuilt index publishes musl binaries a glibc host cannot load. The installer
resolves the engine in tiers, cheapest first:

1. **A wheel built by an earlier run** (`~/.cache/aivoice/wheels`) — seconds, offline.
2. **The official index** — where the binary actually loads (musl, macOS, Windows).
3. **The published wheel** — built once by `.github/workflows/llm-wheel.yml` and
   attached to the `llm-wheel-v1` release, for CPU **and** CUDA. Installs without
   a compiler.
4. **A local compile** — only if none of the above applies, never with
   `--no-compile`. Cached, so it happens at most once per machine.

```bash
./scripts/install_system.sh                # everything; GPU boxes pick the CUDA wheel
./scripts/install_system.sh --no-compile   # published wheel or a clear error
./scripts/install_system.sh --with-llm     # ensure the engine, compiling if it must
./scripts/install_system.sh --dry-run      # show every step, change nothing
```

An NVIDIA driver is detected with `nvidia-smi` and selects the CUDA wheel, which
carries its runtime libraries — the target box needs a driver, not a CUDA
toolkit. `--wheel-base URL` points the installer at a mirror; `AIVOICE_LLM_WHEEL_BASE`
does the same from the environment.

**Prepack for other machines.** Build the slow parts once, then ship them:

```bash
./scripts/install_system.sh --prepack dist/aivoice-bundle
# copy dist/aivoice-bundle to the target, then:
bash dist/aivoice-bundle/install-offline.sh /opt/aivoice
```

---

## ✨ Features <a name="features"></a>

| Feature | Description |
|---|---|
| **Denoise** | Built-in spectral gate (works with numpy 2.x). Optional: pyrnnoise, DeepFilterNet 3. |
| **STT** | faster-whisper base.en INT8 (beam=2, normalize) — ~0.9 s / 3 s audio on 2 vCPU. |
| **Guard** | **5 ms** decision: drop filler, skip LLM for short/grammatical replies. |
| **LLM** | Qwen2.5-1.5B Instruct Q4_K_M — ~13 tok/s warm; `n_ctx=512`, `n_threads=2`, `max_tokens=32`. |
| **TTS** | **Piper** medium ONNX (default), configurable speed/prosody. Kokoro is an opt-in backend. |
| **Streaming** | Translation can stream by clause; grammar rewrites are checked for content loss before playback. |
| **Glossary** | Exact/fuzzy repair + mask/restore so prices/names never disappear. |
| **Glossary mining** | `aivoice glossary suggest` scans saved transcripts for near-miss terms. |
| **Barge-in** | Generation counter flushes playback + drops stale LLM tokens in <1 token. |
| **Push-to-talk** | Socket / stdin / global key — exact boundaries, no silence guessing. |
| **Inbound** | Monitor sink → translate foreign speakers into your headphones. |
| **Packs** | Language/accent bundles (Urdu→English, etc.) as checksum-pinned zips. |
| **Auto-profile** | Detects Discord/Zoom/Game and auto-tunes latency vs correctness. |
| **Metrics** | Per-stage p50/p95 + JSONL sink for Grafana/Loki, optional Prometheus endpoint. |
| **No sound card?** | `scripts/stress_simulated_mic.py` drives the real threads from a WAV. |
| **Release gates** | Every PR runs `scripts/verify_release.py`; nightly gates TTS on RTF/first-clause latency. |

### Speech synthesis modes

| Mode | Backend | Recommended use |
|---|---|---|
| **Passthrough** | Denoise only | Lowest overhead; no transcription/correction/TTS. |
| **Fast call** | Piper, LLM disabled | Lowest-latency live chat and gaming. |
| **Accurate rewrite** | Piper + Qwen2.5 | Grammar correction; waits for complete rewrite. Higher latency. |
| **Speaker timbre preset** | Optional OpenVoice V2 worker | Selected clauses on 4+ CPUs; not real-time cloning. |

Use `--profile fast_call` for responsive, `--profile accurate_rewrite` when
correction matters. `discord`, `game`, `low_latency` are aliases for fast.
`--mode passthrough` denoises only. Speaker timbre is opt-in and may be too slow
for mid-call use on cheap CPUs — benchmark first. See
[`config/clone.example.yaml`](config/clone.example.yaml).

---

## 🧰 Commands <a name="commands"></a>

```bash
aivoice run --profile fast_call        # live pipeline, no LLM build
aivoice run --profile accurate_rewrite # requires llama-cpp-python
aivoice run --ptt                      # push-to-talk (Enter/Enter or socket)
aivoice run --ptt --ptt-socket /tmp/ptt.sock
aivoice run --bypass-key f9             # hold f9: raw mic -> output
aivoice run --bypass-socket /tmp/bypass.sock
aioice cloud-serve --token-file /etc/aivoice.token   # your cloud
aioice run --cloud https://voice.example.com         # thin client
aivoice inbound                        # translate the OTHER person into headphones
aivoice once in.wav -o out.wav
aivoice say "hello"                    # speak into the virtual mic
aivoice bench                          # per-stage p50/p95 latency
aivoice selftest                        # TTS→STT→LLM→TTS round trip
aivoice doctor                         # env / model / audio health
aivoice profile --watch                # auto-detect active app & profile
aivoice packs install pack.zip
aivoice packs use ur-en
aivoice download                       # fetch the models this config needs
aivoice config                         # print effective config
aivoice setup                          # first-run wizard
aivoice consent grant --reference ref.wav --backend expressive-worker:openvoice-runner --yes
aivoice glossary --text "i has went to kubernetes"
aivoice glossary suggest               # mine transcripts for near-miss terms
aivoice upgrade                        # migrate config to current schema
aivoice license                        # GPL/MIT obligations
aivoice privacy                        # what this install stores; --purge deletes
aivoice support                        # redacted diagnostics bundle
```

### Simulated microphone (no sound card)

Run the real VAD → denoise → STT → TTS threads against a WAV or the NOIZEUS
corpus, with hardware-tiered memory ceilings:

```bash
python scripts/stress_simulated_mic.py --fetch-noizeus --content-dir content \
    --mode full --pad-s 0.8 --sentence sp26
python scripts/stress_simulated_mic.py --mode vad --speed 8 --duration 300
```

Measured on 2 vCPU / 4 GB: 821 MB peak, ~1.03 s from last speech sample to
first audio (p95, incl. 350 ms endpointing), 72% CPU, WER 0.000 on NOIZEUS
street noise at 10 dB. The 4 GB tier caps memory at 2662 MB and admits one
call. See [`docs/SIMULATED_MIC.md`](docs/SIMULATED_MIC.md).

Operational notes:

- `aivoice run` and `aivoice inbound` take an exclusive lock on the data root.
- `aivoice download` fetches the Qwen2.5-1.5B weights (ungated; no separate terms acceptance required).
- Set `runtime.metrics_http=127.0.0.1:9109` for Prometheus metrics (loopback only).
- Verify a release artifact with `sha256sum -c SHA256SUMS`.

---

## ⚙️ Configuration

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
aivoice run --set vad.min_silence_ms=260 --set llm.enabled=false
aivoice run --profile fast_call
aivoice run --profile accurate_rewrite
aivoice run --mode passthrough   # denoise only
AIVOICE__RUNTIME__MODE=translate aivoice run
```

Piper's `length_scale` derives from `tts.speed` (`length_scale = 1 / speed`).
`tts.piper_noise_scale` (0.7) and `tts.piper_noise_w_scale` (0.9) make small
prosody adjustments. Leave both expressive-worker fields empty to keep all
synthesis on Piper.

---

## 🎛️ Virtual Microphone

```bash
aivoice route on                 # create (idempotent)
aivoice route status
aivoice route default-on         # make it the system default mic
bash scripts/virtual_mic.sh service-install   # survive reboots
```

In your app (Zoom, Discord, Meet, Waydroid, Chrome): **select "AI_Clean_Microphone"**.

---

## 📖 Glossary (protects facts end-to-end)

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
3. `protect` masks facts as `[[T0]]` before the LLM; `restore` puts them back.
   If the LLM drops a mask, the rewrite is **rejected** and the corrected
   transcript is spoken instead — a price or name **never silently disappears**.

`aivoice glossary suggest` mines saved transcripts for near-miss terms and
proposes variants + new terms. Nothing is edited automatically; review, then add.

---

## 🎯 Push-to-Talk

```bash
aivoice run --ptt --ptt-stdin
aivoice run --ptt --ptt-socket /tmp/ptt.sock
aivoice run --bypass-key f9             # hold f9: raw mic -> output
aivoice run --bypass-socket /tmp/bypass.sock
aivoice run --ptt --ptt-key space
```

No silence detection = no clipping mid-sentence. The moment you release, the
utterance is finalised and the pipeline fires.

---

## 🌐 Inbound Translation

```bash
aivoice inbound --to Urdu
```

Captures the monitor of your default sink, transcribes, translates when the
detected language differs from the target, and speaks the result to your
headphones. Denoise is off by default for speed. Use a headphone output
different from the monitored sink, otherwise the translation loops.

---

## 📦 Language Packs

```bash
aivoice packs install ./ur-en.zip
aivoice packs use ur-en
aivoice packs list
```

A pack is a zip containing `pack.json` + optional `glossary.json`. Only
allow-listed config keys may change.

---

## 📚 Docs <a name="docs"></a>

| Document | What it answers |
|---|---|
| [`docs/SETUP.md`](docs/SETUP.md) | Install, first run, verifying a release artifact |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | Threads, queues, shutdown order |
| [`docs/BENCHMARK.md`](docs/BENCHMARK.md) | Per-stage latency, TTS gate, host caveats |
| [`docs/SIMULATED_MIC.md`](docs/SIMULATED_MIC.md) | NOIZEUS stress runs, hardware tiers, VAD findings |
| [`docs/LIVE_TESTING.md`](docs/LIVE_TESTING.md) | Live Discord/Zoom acceptance checklist |
| [`docs/TROUBLESHOOTING.md`](docs/TROUBLESHOOTING.md) | Common failures and fixes, per platform |
| [`docs/WINDOWS.md`](docs/WINDOWS.md) | Windows 11 install, VB-CABLE routing, Discord setup (experimental) |
| [`docs/FOLLOW_UPS.md`](docs/FOLLOW_UPS.md) | Prioritised follow-up backlog ranked by value, incl. new ideas |
| [`docs/LEGAL.md`](docs/LEGAL.md) | GPL Piper and Qwen licensing notes for distribution |
| [`docs/LAUNCH_READINESS.md`](docs/LAUNCH_READINESS.md) | What is shipped/verified vs. owner-blocked |
| [`docs/REWRITE_FIDELITY.md`](docs/REWRITE_FIDELITY.md) | Why a rewrite is proven before spoken |
| [`docs/LLM_WHEEL.md`](docs/LLM_WHEEL.md) | How the prebuilt LLM wheel is published |

---

## 📦 Distribution

Everything user-writable (models, config, glossary, logs, packs) lives in one
*data root*: `$AIVOICE_ROOT` if set, else the source checkout when running from
git, else `~/.aivoice`. Wheel installs never touch `site-packages` after install.

```bash
# Wheel / sdist
./scripts/release.sh
python scripts/verify_release.py --require-artifacts
pip install "dist/aivoice-*.whl[piper]"
AIVOICE_ROOT=/home/me/voice aivoice download
aivoice run --profile fast_call

# Docker (CPU, models baked in by default)
docker build -t aivoice .
docker run --rm -it --device /dev/snd --group-add="$(id -g audio)" \
  -v "/run/user/$(id -u)/pulse:/run/user/$(id -u)/pulse" \
  -e "PULSE_SERVER=unix:/run/user/$(id -u)/pulse/native" \
  -v aivoice-data:/data aivoice
# headless: WAV in -> processed WAV out
docker run --rm -v aivoice-data:/data aivoice once /data/in.wav -o /data/out.wav

# Source tarball
./scripts/release.sh && tar xzf dist/aivoice-*.tar.gz && cd aivoice-*
./scripts/install_system.sh && .venv/bin/aivoice run --profile fast_call
```

`llama-cpp-python` (Qwen2.5 grammar stage) is optional and not built by default.
Kokoro is also optional: `pip install -e '.[kokoro]'`, then
`aivoice download --only kokoro`, then `--set tts.backend=kokoro`. Piper never
falls back to Kokoro implicitly.

---

## 🤔 Why these models?

| Component | Choice | Size | Rationale |
|---|---|---|---|
| STT | faster-whisper base.en INT8 (default, English) + base multilingual | 142 MB + 142 MB | base.en is English-only and more accurate on noisy English; multilingual base ships by default and is selected automatically for non-English or auto-detected language. |
| LLM | Qwen2.5-1.5B Instruct Q4_K_M | 1.1 GB | 1.5B params fits CPU; instruction-tuned for grammar/translation. |
| TTS | Piper medium ONNX (default) | 63 MB | RTF ~0.1 on CPU; synthesis no longer bottlenecks a turn. |
| TTS (optional) | Kokoro-82M fp32 ONNX | 354 MB | Alternative voices; opt in; fp32 is 2× faster than int8 without VNNI. |
| VAD | Silero v5 int8 ONNX | 0.6 MB | Runs on onnxruntime; avoids 900 MB torch. |
| Denoise | Spectral gate (built-in) | 0 KB | No numpy<2 conflict; good enough for office noise. |

---

## 📋 Requirements

- **Linux** with PulseAudio or PipeWire (tested on Ubuntu 24.04).
- **Python 3.10–3.13** (3.12 recommended; 3.14 too new for wheels).
- **2+ CPU cores**, **4+ GB RAM**, **~3 GB free disk** (2.0 GB of models).
- **No GPU required.**

---

## ⚖️ License

Source is MIT: see [`LICENSE`](LICENSE). A *build* is more than the source — if
you ship `piper-tts` (GPL-3.0-or-later) and the Qwen2.5 weights (Apache-2.0),
those carry their own obligations. Read [`NOTICE`](NOTICE),
[`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md) and
[`docs/LEGAL.md`](docs/LEGAL.md) before distributing a product.

---

<p align="center">
  <sub>Built for people who want a cleaner voice on calls — without changing their call software, and without sending audio anywhere.</sub>
</p>