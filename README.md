<p align="center">
  <img src="docs/assets/hero.svg" alt="Animated isometric AIVoice pipeline: microphone, denoise, Whisper STT, Gemma 3 rewrite and Piper TTS feeding a virtual microphone" width="100%" />
</p>

```
 █████╗ ██╗██╗   ██╗ ██████╗ ██╗ ██████╗███████╗
██╔══██╗██║██║   ██║██╔═══██╗██║██╔════╝██╔════╝
███████║██║██║   ██║██║   ██║██║██║     █████╗
██╔══██║██║╚██╗ ██╔╝██║   ██║██║██║     ██╔══╝
██║  ██║██║ ╚████╔╝ ╚██████╔╝██║╚██████╗███████╗
╚═╝  ╚═╝╚═╝  ╚═══╝   ╚═════╝ ╚═╝ ╚═════╝╚══════╝
```

<h1 align="center">AIVoice</h1>

<p align="center">
  <b>Real-time voice, on CPU, inside the call.</b><br/>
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
  <a href="#quick-start-linux">🚀 Quick start</a> ·
  <a href="#architecture">🏗️ Architecture</a> ·
  <a href="#key-features">✨ Features</a> ·
  <a href="#reference-latency">⏱️ Latency</a> ·
  <a href="#configuration">⚙️ Configuration</a> ·
  <a href="#distribution">📦 Distribution</a>
</p>

> **Project identity:** the repository is **KlangPipe**; the product, Python
> distribution and CLI are **AIVoice** (`aivoice`). The console command, the
> `aivoice` package and the `AIVoice` name in the docs all refer to this project.

AIVoice sits between your microphone and the application you are already in. It
cleans the audio, transcribes it locally, repairs the wording it knows is
commercially important, optionally rewrites or translates it, and speaks the
result into a virtual microphone that Zoom, Discord, Google Meet, Waydroid and
browser calls select like any other input device.

**Platform caveats:** Linux with PulseAudio or PipeWire (`pactl`) is the tested
live-call target (Ubuntu 24.04); allow at least 2 CPU cores, 4 GB RAM and 2 GB
free disk, with 2 vCPU / 7 GB RAM as the measured reference. macOS can run
capture/playback and file workflows but needs a third-party virtual audio
device (BlackHole) for a virtual microphone. On Windows, use WSL2; live audio
routing needs a reachable host PulseAudio/PipeWire server. A GPU is not
required, and no audio leaves the machine.

---

### 📊 At a glance

| | Measured on the 2-vCPU reference | Where it comes from |
|---|---|---|
| **First audio** | 1.03 s p95 from the last speech sample to first audio, endpointing included | [`docs/SIMULATED_MIC.md`](docs/SIMULATED_MIC.md) |
| **Accuracy** | WER 0.000 on NOIZEUS street noise at 10 dB | [`docs/SIMULATED_MIC.md`](docs/SIMULATED_MIC.md) |
| **Synthesis** | Piper RTF 0.039, 148 ms first clause | [`docs/BENCHMARK.md`](docs/BENCHMARK.md) |
| **Memory** | 916 MB peak RSS for a long turn, 2662 MB ceiling on the 4 GB tier | [`docs/SIMULATED_MIC.md`](docs/SIMULATED_MIC.md) |
| **Footprint** | ~0.95 GB of models; Kokoro adds ~354 MB | `aivoice doctor` |

These are recorded measurements, not targets; re-run `aivoice bench` and
[`scripts/stress_simulated_mic.py`](scripts/stress_simulated_mic.py) on your own
hardware before quoting them.

---

## 🏗️ Architecture

```mermaid
flowchart LR
  A["🎙️ Microphone<br/>16 kHz · block framing"] --> B["Spectral gate<br/>~1 ms"]
  B --> C["faster-whisper base.en<br/>int8 · p50 0.9 s"]
  C --> D{"Fast-skip guard<br/>5 ms"}
  D -->|"filler / short reply"| H["Clause splitter"]
  D --> E["Glossary<br/>repair + mask"]
  E --> F["Gemma 3 1B<br/>rewrite or translate"]
  F --> G["Content-retention check"]
  G --> H
  H --> I["Piper TTS<br/>first clause first"]
  I --> J["Virtual mic<br/>AI_Clean_Mic"]
  G -.->|"a fact went missing → speak the transcript"| H
  E -.->|"canonical names and prices restored"| G
```

The glossary is the spine of the design: it biases Whisper's decoder toward
canonical spellings, repairs near-misses, and masks names, prices and times as
`[[T0]]` before the language model sees them. If the model drops a mask, the
rewrite is rejected and the corrected transcript is spoken instead. Every
stage is bounded by a timeout and accepts a barge-in signal that aborts within
one token.

| Stage | Default | p50 | p95 |
|---|---|---|---|
| Denoise | spectral gate (numpy 2.x) | 1 ms | 2 ms |
| STT | faster-whisper base.en INT8, beam 2 | 0.9 s | 0.95 s |
| Guard | fast-skip decision | 0.1 ms | 0.2 ms |
| LLM | Gemma 3 1B Instruct Q4_K_M | 1.8 s | 2.0 s |
| TTS | Piper medium ONNX | 0.4 s | 0.5 s |

Full tables, host-load caveats and the deliberate non-changes are in
[`docs/BENCHMARK.md`](docs/BENCHMARK.md); [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
documents the threads, queues and shutdown order.

---

## 🚀 Quick Start (Linux)

One install command and a first-run wizard, no root and no hand-built
virtualenv:

```bash
bash scripts/install.sh     # detects prerequisites, installs into ~/.local
aivoice setup               # picks devices, tests TTS + LLM, writes the config
aivoice run --profile fast_call
```

`install.sh` checks `pactl`, a running PipeWire/PulseAudio server, `ffmpeg`,
PortAudio and Python 3.10-3.13. If something is missing it prints the exact
package-manager command for your distribution and stops before changing
anything, rather than failing inside a traceback later. It then installs the
pinned runtime plus the TTS engine into a private venv and writes the `aivoice`
launcher.

`aivoice setup` is a real wizard: it enumerates capture/playback devices,
prefers `AI_Virtual_Mic` as the output target, synthesizes a test phrase and
rejects silence, makes one real LLM call, then validates and atomically writes
the config. Re-running it is safe and keeps your choices. Full details:
[`docs/SETUP.md`](docs/SETUP.md).

On a machine with no microphone or audio server (CI, containers), run the whole
flow against deterministic fakes:

```bash
aivoice setup --simulate --non-interactive
```

There is no distro package, AppImage or Flatpak yet; `scripts/install.sh` is the
supported install path.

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
pip install -r requirements-piper.txt   # default TTS engine (GPL-3.0; see docs/LEGAL.md)
pip install -e .

# optional: accurate-rewrite mode (5-20 min CPU build)
CMAKE_ARGS="-DGGML_NATIVE=ON" MAKEFLAGS="-j$(nproc)" \
  pip install --no-cache-dir llama-cpp-python==0.3.38

# models (~0.95 GB; Kokoro is opt-in) and the virtual mic
python -m aivoice download
bash scripts/virtual_mic.sh on
aivoice run --profile fast_call
```

Or use the one-shot installer for the fast path:

```bash
./scripts/install_system.sh
```

### 🧩 LLM engine: no 20-minute compile, and an offline bundle

`llama-cpp-python` has no glibc wheel anywhere: PyPI ships an sdist, and the
official prebuilt index publishes musl `linux_x86_64` binaries that a glibc host
cannot load. The installer resolves the engine in tiers, cheapest first:

1. **A wheel built by an earlier run** (`~/.cache/aivoice/wheels`) - seconds, offline.
2. **The official index** - used where the binary actually loads (musl, macOS, Windows).
3. **The published wheel** - built once by `.github/workflows/llm-wheel.yml` and
   attached to the `llm-wheel-v1` release, for CPU **and** CUDA. This is the path
   that installs without a compiler.
4. **A local compile** - only if none of the above applies, and never with
   `--no-compile`. The result is cached, so it happens at most once per machine.

```bash
./scripts/install_system.sh                # everything; GPU boxes pick the CUDA wheel
./scripts/install_system.sh --no-compile   # one-click: published wheel or a clear error
./scripts/install_system.sh --with-llm     # ensure the engine, compiling if it must
./scripts/install_system.sh --dry-run      # show every step, change nothing
```

An NVIDIA driver is detected with `nvidia-smi` and selects the CUDA wheel, which
carries its runtime libraries - the target box needs a driver, not a CUDA
toolkit. `--wheel-base URL` points the installer at a mirror of the release
assets; `AIVOICE_LLM_WHEEL_BASE` does the same from the environment.

The `llm-wheel` workflow publishes `<variant>/index.txt` (`<sha256>  <file>`) so
the installer verifies what it downloads before installing it. Until the
`llm-wheel-v1` release exists, a default install says so and skips the compile,
and `--no-compile` stops with the Actions link to click. Step-by-step:
[`docs/LLM_WHEEL.md`](docs/LLM_WHEEL.md).

**Prepack for other machines.** Build the slow parts once, then ship them:

```bash
./scripts/install_system.sh --prepack dist/aivoice-bundle
# ...copy dist/aivoice-bundle to the target, then:
bash dist/aivoice-bundle/install-offline.sh /opt/aivoice
```

The bundle holds every dependency wheel (core + Piper + the LLM engine's own
dependencies), the compiled LLM wheel, the model weights, an offline installer
and a `MANIFEST.json` + `sha256sums.txt`. It needs no network and no compiler on
the target; `--from-prepackage DIR` installs one into the current checkout after
verifying its checksums.

---

## ✨ Key Features

| Feature | Description |
|---------|-------------|
| **Denoise** | Built-in spectral gate (works with numpy 2.x). Optional: pyrnnoise, DeepFilterNet 3. |
| **STT** | faster-whisper base.en INT8 (beam=2, normalize) — ~0.9 s / 3 s audio on 2 vCPU. |
| **Guard** | **5 ms** decision: drop filler, skip LLM for short/grammatical replies. |
| **LLM** | Gemma 3 1B Instruct Q4_K_M — ~13 tok/s warm; `n_ctx=512`, `n_threads=2`, `max_tokens=32` on 2 vCPU. |
| **TTS** | **Piper** medium ONNX (default), with configurable speed and prosody. Kokoro is a separately installed/downloaded opt-in backend. |
| **Streaming** | Translation can stream by clause; grammar rewrites are checked for content loss before playback. |
| **Glossary** | Exact/fuzzy repair + mask/restore so prices/names never disappear. |
| **Glossary mining** | `aivoice glossary suggest` scans saved transcripts for near-miss terms and proposes the variants to add. |
| **Barge-in** | Generation counter flushes playback + drops stale LLM tokens in <1 token. |
| **Push-to-talk** | Socket / stdin / global key — exact boundaries, no silence guessing. |
| **Inbound** | Monitor sink → translate foreign speakers into your headphones. |
| **Packs** | Language/accent bundles (Urdu→English, etc.) as checksum-pinned zips (HTTPS-only, `--sha256`). |
| **Auto-profile** | Detects Discord/Zoom/Game and auto-tunes latency vs correctness. |
| **Metrics** | Per-stage p50/p95 + JSONL sink for Grafana/Loki, optional Prometheus endpoint. |
| **Release gates** | Every PR build runs `scripts/verify_release.py`; the nightly real-model job gates TTS on RTF and first-clause latency. |
| **No sound card?** | `scripts/stress_simulated_mic.py` drives the real threads from a WAV or the NOIZEUS corpus, with an RSS ceiling. |

### 🗣️ Speech synthesis modes

| Mode | Backend | Recommended use |
|------|---------|-----------------|
| **Passthrough** | Denoise only | Lowest processing overhead; no transcription, correction, or TTS. |
| **Fast call** | Piper, LLM disabled | Lowest-latency live chat and gaming. |
| **Accurate rewrite** | Piper + Gemma | Grammar correction; waits for a complete rewrite and checks content retention before speaking. Higher latency. |
| **Speaker timbre preset** | Optional persistent OpenVoice V2 worker | Selected clauses when at least four CPUs are available; not real-time audio-to-audio cloning. |

Use `--profile fast_call` for the responsive profile or
`--profile accurate_rewrite` when correction matters more than latency.
`discord`, `game`, and `low_latency` remain aliases for the fast behavior.
Use `--mode passthrough` for denoising without speech recognition or synthesis.
Speaker timbre conversion is opt-in and starts a warm worker during preparation
when configured and CPU-eligible; it is bypassed by fast-call profiles. This
text-to-speech conversion transfers a clean speaker's timbre rather than
cloning live audio or its natural emotion, and may be too slow for mid-call use
on inexpensive CPUs. Treat it as an optional voice preset for calls or
storytelling, and benchmark before enabling it. See
[`config/clone.example.yaml`](config/clone.example.yaml) for setup.

---

## 🧰 Commands

```bash
aivoice run --profile fast_call  # live pipeline without the optional LLM build
aivoice run --profile accurate_rewrite  # requires llama-cpp-python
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
aivoice download            # fetch models (incl. the default base.en STT)
aivoice config              # print effective config
aivoice setup              # first-run wizard (devices, TTS/LLM checks, config)
aivoice consent grant --reference ref.wav --backend expressive-worker:openvoice-runner --yes
aivoice consent list       # cloning consent ledger (see docs/SETUP.md)
aivoice consent verify     # check the ledger's SHA-256 chain is intact
aivoice glossary --text "i has went to kubernetes"
aivoice glossary suggest      # mine saved transcripts for near-miss terms
aivoice upgrade            # migrate an existing config to the current schema
aivoice license            # GPL/MIT obligations of this install
aivoice privacy            # what this install stores; --purge deletes it
aivoice support            # redacted diagnostics bundle for a support ticket
```

### 🎧 Simulated microphone (no sound card)

Run the real VAD → denoise → STT → TTS threads against a WAV or the real
NOIZEUS corpus, with hardware-tiered memory ceilings and per-stream admission,
on CI or a container:

```bash
# fetch the corpus (free for non-commercial research) and score one sentence:
python scripts/stress_simulated_mic.py --fetch-noizeus --content-dir content \
    --mode full --pad-s 0.8 --sentence sp26
# or synthesise 120 s of cadence offline, no download, and load it 8x faster:
python scripts/stress_simulated_mic.py --mode vad --speed 8 --duration 300
```

Measured on 2 vCPU / 4 GB: 821 MB peak, ~1.03 s from the last speech sample to
first audio (p95, incl. 350 ms endpointing), 72% CPU, and WER 0.000 on NOIZEUS
street noise at 10 dB; `min_silence_ms: 250` removes 100 ms of it. The 4 GB tier
caps memory at 2662 MB and admits one call; the guard trips 10% below the
ceiling so a model load cannot overshoot it. See
[`docs/SIMULATED_MIC.md`](docs/SIMULATED_MIC.md) for the full results, the
hardware tiers, the noisy-audio VAD findings and Codespaces instructions.

Operational notes:

* `aivoice run` and `aivoice inbound` take an exclusive lock on the data root, so
a second pipeline exits instead of publishing into the same virtual mic.
* `aivoice download` needs `--accept-model-terms` before it will fetch the Gemma
weights; the other model groups are not gated.
* Set `runtime.metrics_http=127.0.0.1:9109` to serve Prometheus metrics while
the pipeline runs (loopback only), alongside `logs/metrics.jsonl`.
* A release artifact can be checked with `sha256sum -c SHA256SUMS` and
`gh attestation verify`; see [docs/SETUP.md](docs/SETUP.md#verifying-a-release-artifact).

For a reproducible Discord/live-voice test and acceptance checklist, see
[`docs/LIVE_TESTING.md`](docs/LIVE_TESTING.md).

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
aivoice run --set vad.min_silence_ms=260 --set llm.enabled=false  # Discord low-latency
aivoice run --profile fast_call
aivoice run --profile accurate_rewrite
aivoice run --mode passthrough  # denoise only; no STT, LLM, or TTS
AIVOICE__RUNTIME__MODE=translate aivoice run
```

Piper's `length_scale` is derived from `tts.speed` (`length_scale = 1 / speed`);
`tts.piper_noise_scale` and `tts.piper_noise_w_scale` make small prosody
adjustments without an additional processing stage. The defaults are `0.7` and
`0.9`. For optional speaker-timbre routing, configure
`tts.expressive_worker_command` as shown in the clone example to keep an
OpenVoice process warm across clauses. `tts.expressive_command` remains
available for simpler one-shot commands, but starts a process per routed clause.
Leave both empty to keep all synthesis on Piper; this optional conversion
synthesizes from text and is not live audio-to-audio voice cloning.

---

## 🎛️ Virtual Microphone (PulseAudio / PipeWire)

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

## ⏱️ Reference latency

The following are observed measurements on a 2-vCPU, 3.2 GHz CPU-only
environment, not performance guarantees. Re-run `aivoice bench` on the target
machine for local results.

| Stage | p50 | p95 | Notes |
|-------|-----|-----|-------|
| Denoise (spectral) | 1 ms | 2 ms | negligible |
| STT (Whisper base.en int8) | 0.9 s | 0.95 s | 3 s audio → 0.95 s |
| Guard | 0.1 ms | 0.2 ms | fast-skip decision |
| LLM (Gemma 3 1B Q4_K_M) | 1.8 s | 2.0 s | warm short rewrite; `n_ctx=512`, `n_threads=2`, `max_tokens=32` |
| TTS (Piper medium) | 0.4 s | 0.5 s | per clause, RTF ~0.1x — no longer the bottleneck |
| TTS (Kokoro fp32, optional) | 3.4 s | 4.3 s | per clause, RTF ~1.1x |

Translation can start Piper on the first clause while the LLM generates later
text. Grammar rewrites are buffered until generation completes so AIVoice can
reject outputs that drop too much source text; this adds rewrite latency but
prevents the kind of omissions found in local testing. The optional OpenVoice
command has materially higher startup and synthesis latency; use it selectively.

On the 2-vCPU reference environment, the LLM remains the dominant cost
(~1.8–2.0 s measured) for turns that need a rewrite. See
[`docs/BENCHMARK.md`](docs/BENCHMARK.md) for the full run and end-to-end
estimates. Push-to-talk, fast-skip, and `llm.n_ctx=512` /
`llm.max_tokens=32` reduce work for short replies, and the rewrite budget scales
with the input (`3 × words + 8`) so a short sentence never waits out the cap. The Kokoro int8 graph is not
recommended on CPUs without VNNI; it measured about 2.5× slower than fp32 in
the reference tests.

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
3. `protect` masks facts as `[[T0]]` before the LLM; `restore` puts them back. If the LLM drops a mask, the rewrite is **rejected** and the corrected transcript is spoken instead — a price or name **never silently disappears**.

The model is only as good as its variants, and the spellings it misses are
already in your logs. `suggest` mines what this install saved
(`runtime.save_wav_dir/utt_*.txt`, the transcript lines in `logs/`, or paths you
pass with `--from`) and reports two kinds of suggestion:

* **variants** — token windows that scored **below** the auto-correct threshold
  but close enough to be worth pinning;
* **new terms** — capitalised names repeated away from the start of a sentence
  (or with inner capitals/digits) that the glossary does not know at all.

```bash
$ aivoice glossary suggest
scanned 37 file(s) · 4.2 MB · 1,204 transcript(s) · skipped 2 · 8,112 windows scored (457,788 filler windows skipped) in 1.9 s

  kind      canonical            spelling             score  seen  source
  variant   Kubernetes           kuberneddies          0.82     6  utt_0043.txt (+2)
  new term  Halcyon Freight      Halcyon Freight          —     4  call.log

add a variant in /home/me/.aivoice/config/glossary.json:
  {"canonical": "Kubernetes", "variants": ["kuberneddies"]}
add a new term in /home/me/.aivoice/config/glossary.json:
  {"canonical": "Halcyon Freight"}
```

Nothing is edited automatically: review the list, then add what you recognise.
`--min-count` (default 2), `--min-score` (default 0.62), `--limit`, `--json` and
`--no-new-terms` control the report. `--max-files` (default 5000) and
`--max-mb` (default 256) bound or widen the scan; pass a larger value to search
a bigger archive, or a small one to sample quickly. Windows that already match a term —
including "Kubernetes and" — are excluded, the tightest window in each region
wins, and a word the repair pass already fixes blocks wider sentence fragments,
so a suggestion is a real spelling, not a clipped sentence.

Mining is built for months of logs. A window made only of words that dominate
the corpus (plus English function words) is skipped without scoring, each
canonical term is indexed by character trigrams, and only terms that share
enough trigrams reach the similarity comparison. Measured here on synthetic
corpora: 3,000 transcripts / 120k tokens scored in 1.9 s (1,018 comparisons
instead of 7.2 M), and a 1,500-file / 30,000-transcript / 4.6 MB directory in
6.6 s with 1.98 M filler windows skipped. The scan summary always reports the
files, bytes, transcripts, skipped files, scored windows and elapsed time so a
slow run is attributable; the defaults cap a scan at 5,000 files, 8 MB per file
and 256 MB in total, and a cap that is hit is printed as a note.

---

## 🎯 Push-to-Talk (exact boundaries)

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

## 🌐 Inbound Translation (other person → your headphones)

```bash
aivoice inbound --to Urdu
```

Captures the **monitor of your default sink** (what you hear via PulseAudio/PipeWire `default.monitor`), transcribes, translates when the detected language differs from the target, and speaks the result to your headphones. Denoise is off by default for speed and the synthesized translation uses the fast Piper voice. Use a headphone output that is different from the monitored sink, otherwise the translation is captured again and loops.

---

## 📦 Language Packs

```bash
aivoice packs install ./ur-en.zip
aivoice packs use ur-en
aivoice packs list
```

A pack is a zip containing `pack.json` + optional `glossary.json`. Only allow-listed config keys may change.

---

## 🎙️ Optional OpenVoice V2 identity mode

The hybrid configuration keeps Piper as the normal synthesis path and starts an
optional worker during model warmup. A worker accepts JSON lines on stdin and
returns a JSON response after writing the requested WAV. Its startup command
uses `{python}`, `{ref}`, `{cache}`, `{lang}` and `{voice}` placeholders.
Configure `expressive_worker_command` and the CPU/length thresholds in `tts`;
routing is disabled when the worker and one-shot command are both empty.

`config/clone.example.yaml` provides a hybrid template:

```bash
aivoice run --config config/clone.example.yaml
```

`examples/cloner_openvoice2.py --serve` loads OpenVoice and the speaker
embeddings once, then reuses them for each selected clause. A short reference
clip supplies speaker identity; it does not itself provide emotion or stress
cues. The base TTS and preserved punctuation determine delivery. Warm reuse
avoids model reloads per clause, but conversion still costs more than Piper and
startup takes longer. Benchmark on the target machine before live use.
`expressive_command` remains available for one-shot WAV-producing commands.

For applications that need every utterance cloned, the existing
`tts.backend: command` plus `tts.command` settings still select a command
backend unconditionally. That mode does not retain Piper's low-latency behavior.

### Piper vs Kokoro

Piper is the default because it is ~10× faster (RTF ~0.1). The tradeoffs are
real: Kokoro has richer breath/pitch inflection, one `voices-v1.0.bin` holding
dozens of voices, and cleaner text normalization. For a small prosody
adjustment without another model pass, Piper uses `length_scale` (derived from
`tts.speed`), `tts.piper_noise_scale` (default `0.7`) and
`tts.piper_noise_w_scale` (default `0.9`). To use Kokoro, install
`pip install -e '.[kokoro]'`, download with `aivoice download --only kokoro`,
then select it with `--set tts.backend=kokoro`.

---

## 📚 Documentation

| Document | What it answers |
|---|---|
| [`docs/SETUP.md`](docs/SETUP.md) | Install, first run, verifying a release artifact |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | Threads, queues, shutdown order, why each stage is built the way it is |
| [`docs/BENCHMARK.md`](docs/BENCHMARK.md) | Per-stage latency, the TTS gate, host-load caveats, deliberate non-changes |
| [`docs/SIMULATED_MIC.md`](docs/SIMULATED_MIC.md) | NOIZEUS stress runs, hardware tiers, VAD findings, memory ceilings |
| [`docs/LIVE_TESTING.md`](docs/LIVE_TESTING.md) | The live Discord/Zoom acceptance checklist |
| [`docs/TROUBLESHOOTING.md`](docs/TROUBLESHOOTING.md) | Every common failure and its fix, per platform |
| [`docs/LEGAL.md`](docs/LEGAL.md) | What GPL Piper and the Gemma Terms mean for distribution |
| [`docs/LAUNCH_READINESS.md`](docs/LAUNCH_READINESS.md) | What is shipped and verified, and what only the owner can unblock |
| [`docs/REWRITE_FIDELITY.md`](docs/REWRITE_FIDELITY.md) | Why a rewrite is proven before it is spoken, with the A/B latency and memory numbers |
| [`docs/LLM_WHEEL.md`](docs/LLM_WHEEL.md) | How the prebuilt LLM wheel is published, what to click for the first build, and the review behind it |

---

## 🗂️ Project Structure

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
│   ├── suggest.py       # mine transcripts for near-miss terms
│   └── guard.py         # 5 ms fast-skip decision
├── metrics.py           # percentiles + counters + JSONL
├── errors.py            # typed exceptions
└── logging_setup.py
scripts/
├── install_system.sh    # one-shot installer + cached/prebuilt LLM wheel + --prepack
├── virtual_mic.sh       # sink + remap source + systemd unit
├── release.sh           # build sdist + wheel + SHA256SUMS
├── verify_release.py    # packaging preflight for the source tree and artifacts
├── bench_tts.py         # TTS latency/RTF gate for the configured backend
└── run.sh               # convenience launcher
examples/
└── cloner_openvoice2.py # zero-shot TTS backend for tts.backend: command
config/
├── default.yaml         # all defaults
└── glossary.json        # business terms
docs/
└── LIVE_TESTING.md      # live Discord/audio acceptance checklist
tests/
├── test_config.py
├── test_guard.py
├── test_chunker.py
├── test_glossary.py
├── test_glossary_suggest.py
├── test_metrics.py
├── test_audio.py
├── test_llm.py
├── test_download.py
├── test_doctor.py
├── test_profiles.py
└── test_tts.py
.github/workflows/ci.yml # test and lint checks
Dockerfile / docker-entrypoint.sh   # CPU container, models in /data
models/                  # default downloads (~0.95 GB); Kokoro adds ~354 MB
```

---

## 📦 Distribution

Everything user-writable (models, config, glossary, logs, packs) lives in one
*data root*: `$AIVOICE_ROOT` if set, else the source checkout when running from
git, else `~/.aivoice`. Wheel installs therefore never touch `site-packages`
after install; a starter `config/default.yaml` + `glossary.json` are seeded into
the data root on first run.

```bash
# 1) Wheel / sdist
./scripts/release.sh                 # -> dist/aivoice-<ver>.{whl,tar.gz} + SHA256SUMS
python scripts/verify_release.py --require-artifacts   # metadata + artifact preflight
pip install "dist/aivoice-*.whl[piper]"   # or install -r requirements-piper.txt afterwards
AIVOICE_ROOT=/home/me/voice aivoice download
aivoice run --profile fast_call

# 2) Docker (CPU, models baked in by default)
#    or pull the image `main` builds and pushes to GHCR:
#    docker pull ghcr.io/<owner>/aivoice:latest
docker build -t aivoice .
docker build --build-arg WITH_MODELS=0 -t aivoice .   # slim: fetch on first start

# host audio for the live pipeline:
docker run --rm -it --device /dev/snd --group-add="$(id -g audio)" \
  -v "/run/user/$(id -u)/pulse:/run/user/$(id -u)/pulse" \
  -e "PULSE_SERVER=unix:/run/user/$(id -u)/pulse/native" \
  -v aivoice-data:/data aivoice
# the named volume persists config, speaker references and logs;
# on the first start the baked-in weights are copied into it once

# headless: WAV in -> processed WAV out (no audio hardware needed).
# The image entrypoint already execs `aivoice`, so pass the subcommand only.
docker run --rm -v aivoice-data:/data aivoice once /data/in.wav -o /data/out.wav

# 3) Source tarball
./scripts/release.sh && tar xzf dist/aivoice-<ver>.tar.gz && cd aivoice-*
./scripts/install_system.sh && .venv/bin/aivoice run --profile fast_call
```

`llama-cpp-python` (the Gemma 3 grammar stage) is optional and is not built by
default by the installer or Docker image. Prebuilt wheels do not cover the
`gemma3` architecture, so opt in with `./scripts/install_system.sh --with-llm`
or Docker's `--build-arg LLM=1` (a one-time source build, typically 5–20 min).
Kokoro is also optional: install it with `pip install -e '.[kokoro]'`, download
its model files with `aivoice download --only kokoro`, then select it with
`--set tts.backend=kokoro`. Piper never falls back to Kokoro implicitly.

---

## 🤔 Why These Models?

| Component | Choice | Size | Rationale |
|-----------|--------|------|-----------|
| STT | faster-whisper base.en INT8 (default) | 142 MB | WER 0.25 on clean audio (vs 0.5 for tiny); beam 2; supports en/ur/hi. |
| LLM | Gemma 3 1B Instruct Q4_K_M | 806 MB | 1B params fits CPU; instruction-tuned for grammar/translation. |
| TTS | Piper medium ONNX (default) | 63 MB | RTF ~0.1 on CPU; synthesis no longer bottlenecks a turn. |
| TTS (optional) | Kokoro-82M fp32 ONNX | 354 MB | Alternative voices; opt in explicitly; fp32 is **2× faster than int8** on CPUs without VNNI. |
| VAD | Silero v5 int8 ONNX | 0.6 MB | Runs directly on onnxruntime; avoids 900 MB torch. |
| Denoise | Spectral gate (built-in) | 0 KB | No numpy<2 conflict; good enough for office noise. |

---

## 📋 Requirements

- **Linux** with PulseAudio or PipeWire (tested on Ubuntu 24.04).
- **Python 3.10–3.13** (3.12 recommended; 3.14 is too new for wheels).
- **2+ CPU cores**, **4+ GB RAM**, **~2 GB disk** for models.
- **No GPU required.**

---

## ⚖️ License

The source in this repository is MIT: see [`LICENSE`](LICENSE).

A *build* is more than the source. If you ship `piper-tts` (GPL-3.0-or-later)
and the Gemma 3 weights (Gemma Terms of Use), those carry their own
obligations: read [`NOTICE`](NOTICE), [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md)
and [`docs/LEGAL.md`](docs/LEGAL.md) before distributing a product.
`pip install aivoice` alone installs only permissively licensed dependencies.