# Changelog

All notable changes are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- **Hybrid cloud-first routing.** `cloud.url` with `cloud.stt/llm/tts` moves
  individual stages to a relay; `prepare()` stops loading the local model for a
  stage that is routed to the cloud, and only loads Piper as the TTS fallback.
  New endpoints `/v1/stt`, `/v1/llm`, `/v1/tts` and `/v1/capabilities`; every
  request has an `X-Request-ID`, bounded retries only for transport/5xx, and
  structured errors. Cloud LLM output is checked with the existing
  content-retention guard; cloud failures fall back to local stages or the
  transcript. Capabilities report the TTS backend and hardware tier, not a GPU
  claim. Real loopback stage numbers: STT 2.1-2.2 s for a 6.6 s clip, LLM
  752 ms cold/1 ms cached, Piper TTS 86-89 ms. Chatterbox runs on the relay via
  `--set tts.backend=chatterbox` but its `generate(text)` adapter is not
  streaming and multilingual output is not claimed. `tts.voice_ref` is now
  passed to Chatterbox as `audio_prompt_path` and the relay accepts a validated
  `--reference-voice`; unknown voices and non-Chatterbox backends are refused.
  None of the GPU path was run here. `AIVOICE_CLOUD_URL` configures the relay
  without YAML, and unset stage flags are adaptive: cloud LLM/TTS on every tier,
  cloud STT only on `entry_cpu`.
- **Your own cloud relay.** `aivoice cloud-serve` runs denoise/STT/LLM/TTS on
  the machine you choose (Azure, Google Compute Engine/Cloud Run, any box) and
  `aivoice run --cloud` / `aivoice once --cloud` forward each turn and play the
  reply, so a Shadow PC or phone needs no models. One shared bearer token
  (constant-time), refused on a non-loopback bind without it; HTTPS belongs to
  a reverse proxy; 8 MB / 60 s PCM16 caps and no streaming. Verified over
  loopback with the real models: three clips at 4.45/2.28/3.28 s wall and
  3930/1937/2738 ms cloud, reply WAVs 5.24/3.40/3.28 s at 22.05 kHz, and a
  clean 401 without the token. `tests/test_cloud.py` covers the contract;
  an Azure/Google deployment, TLS proxy, phone app and live cloud audio are
  not verified. See `docs/CLOUD.md`.
- **Adaptive quality governor.** Baselines were collected first: idle first audio
  p50 1326 / p95 1534 ms, +10.7 ms/turn drift; with three busy threads
  5872 / 9017 ms and **+405 ms/turn**. Only then does the governor promote,
  after 2 s over 80 % of the machine or 4000 ms first audio: level 1 fast-skips
  the LLM (the words still come out), level 2 also uses STT beam 1 and raw
  frames (denoise off). It demotes after 6 s at 55 % / 2500 ms and `stop()`
  restores. In the overloaded run the governed drift is −282 ms/turn: growth
  stops, though p50 does not improve. `scripts/bench_pipeline_latency.py`
  measures first audio, p50/p95/max, RAM, CPU, cold-vs-warm, drift and the
  CPU-only path. The governor and the benchmark no longer need psutil: CPU comes
  from `os.times()` and RSS from `/proc/self/status` (standard library), with the
  same one-core convention. Three governed overload reruns: p50 6100/6092/6349 ms
  (mean 6180), p95 6818/7456/7072 ms, drift −201/−336/−192 ms/turn, level 2
  every time. Verdict: keep the governor for the drift and p95, but level 2 is
  reached in seconds every run, so the three-level split still needs a milder
  one-thread run to justify itself. `docs/MEASUREMENTS.md` holds every number
  and the fresh-prefix installation checks (`install.sh --simulate`, SHA-256 `download --verify`,
  setup twice, selftest, support bundle); live `aivoice run` stops at PortAudio
  in this container.
- **Instant bypass: a hotkey sends the raw microphone to the output.**
  `--bypass-key` (hold; needs optional `pynput`) or `--bypass-socket`
  (`down`/`up`/`toggle`) flush the stale reply through `AudioPlayer.flush()`
  — no device reopen — and route every captured block straight to the player.
  Bypassed audio never enters the VAD/STT queues, the pending capture is
  dropped and the segmenter reset on release, so minutes of raw microphone
  cannot be transcribed late. Barge-in now uses the same flush instead of
  `stop()`, which closed the output device and left the watchdog to reopen it.
  `tests/test_instant_bypass.py` covers routing, the flush, the socket and stop.
- **The ten-stage pipeline has fourteen measured end-to-end checks.**
  `scripts/pipeline_checks.py` drives VAD, denoise, STT, glossary, fast-skip,
  LLM, validation, chunking and TTS on real speech and reports `PASS`/`FAIL`/`SKIP`
  per scenario, with WER and latency; twelve of the fourteen run here. The
  procedure and the measured table are in `docs/PIPELINE_CHECKS.md`.
- **Real Urdu and Urdu-English benchmark audio.** `scripts/fetch_urdu_corpus.py`
  fetches the manually corrected UrduSpeech benchmark split (CC BY 4.0): 30 Urdu
  and 34 code-switched recordings. Urdu WER 0.208 on the first real clip; the
  mixed clip measures 1.043 with VAD + auto-detect and 0.449 whole-clip with
  `ur` forced, which is a measured failure of code-switch decoding, not a skip.
- **Denoise comparisons for four backends.** `scripts/bench_wer_corpus.py` now
  selects `none`/`spectral`/`rnnoise`/`deepfilter`, the synthetic noise kind
  (white/pink/babble), the bypass threshold and AGC, and reports per-cell
  applied counts plus current and peak RSS. `docs/BENCHMARK.md` has the measured
  table (page 20 utterances / 301 words). `scripts/hardware_check.py` and
  `docs/HARDWARE_VALIDATION.md` prepare the microphone/virtual-mic procedure.

### Fixed

- **`--only` no longer bypasses the hardware tier.** `download_all()` applied
  tier filtering only when `--only` was omitted, so `aivoice download --only llm`
  fetched the GPU-only Qwen 3B weights on a CPU box and `--only stt` fetched
  Whisper large-v3-turbo. Both `aivoice download` and `aivoice doctor` now
  select through one `select_artifacts()` path, so an explicit `--tier` still
  wins and doctor checks exactly the files a download would install.
  `tests/test_download_tiers.py` covers `entry_cpu`, `mid_tier` and
  `gpu_ultra`.
- **The CI test matrix runs without downloaded weights again.**
  `test_transcribe_uses_rescue_model_path_when_low_confidence` faked the Whisper
  engine but not model resolution, so `load()` raised `ModelMissingError` on any
  machine without `models/faster-whisper-base.en`; it passed locally only
  because the weights exist there. All four jobs (3.10, 3.11, 3.12, 3.13) were
  red from the commit that added it. The test now fakes resolution too and
  asserts the rescue pass actually happened.
- **The real-model E2E suite skips when its engines are missing.** It gated
  only on the weight files, so a workspace with the weights and no
  `llama-cpp-python`/`piper-tts` failed the default suite instead of skipping;
  the skip condition now also checks the engines the configured stages import.
- **`peak_rss_mb()` was not a peak.** It returned the live RSS, which falls when
  a model is freed, so every "peak" could be the lowest reading of the run. It
  now reads `ru_maxrss`; `current_rss_mb()` is the live value, and the reports
  carry both.
- **Urdu WER was a fake 0.0.** `normalize()` tokenised with `[a-z0-9']+`, so an
  Urdu reference and hypothesis both became empty and `corpus_wer()` returned
  0.0. The tokeniser is Unicode-based now and the same clip measures 0.208.
- **Translate mode spoke the English sentence.** The fast-skip guard saw a
  grammatical sentence and returned it unchanged, so `--mode translate` never
  called the LLM. Translate now forces a rewrite, the target language is an
  explicit choice (the prompt default is English), and scenario 8 fails if the
  output equals the transcript.
- **An LLM failure dropped the turn.** A missing or crashed LLM raised out of
  `process_file` and the live worker. Both now log it, count `llm_failed` and
  speak the corrected transcript, so an unavailable model leaves the words but
  not the silence.

### Changed

- **The denoising benchmark now measures a real WER.** The old
  `scripts/bench_denoise_wer.py` scored a synthetic tone pattern and, without
  a Whisper model, substituted fixed hypothesis strings chosen from the input
  RMS, then printed them as "raw WER" and "denoised WER". It is now a
  synthetic smoke test (`scripts/smoke_denoise.py`, SNR in/out and latency, no
  accuracy claim), and `scripts/bench_wer_corpus.py` measures raw-versus-denoised
  WER on 30 real LibriSpeech utterances with published transcripts
  (`scripts/fetch_wer_corpus.py`, CC BY 4.0) at -10 to +20 dB SNR with a real
  faster-whisper model, reporting denoise/STT latency, RTF and RSS. Both
  scripts refuse to run without the real weights and corpus.
- **The rescue model is measurable and releasable.** `stt.rescue_cache`
  (default `true`) keeps the rescue model loaded between uncertain turns;
  `--set stt.rescue_cache=false` releases it after each rescue pass, trading a
  reload for its RAM. `scripts/bench_rescue_memory.py` measures first-pass
  RSS, the growth from the rescue model, cold versus warm rescue latency, both
  policies and the release on `close()`.
- **Passthrough mode gets the device watchdog.** It started no health worker,
  so a USB/Bluetooth loss during a passthrough call was never recovered. The
  same watchdog now runs there, and `_health_done` is set on every exit so
  shutdown can wait for it deterministically.
- **A bare `aivoice download` installs what the config needs.** It always
  fetched the Kokoro backend (354 MB) even with `tts.backend: piper`, and Qwen
  with `llm.enabled: false`. It now uses the same `required_groups()` set
  `aivoice doctor` verifies: the default Piper config fetches 2.0 GB on a
  mid-tier CPU (1.4 GB entry, 4.6 GB GPU), and selecting Kokoro swaps Piper's
  63 MB for 354 MB. `--only` still forces one group, and a passthrough config
  downloads nothing.
- **`aivoice support` reports model presence for this install.**
  `models_present()` required the GPU-only turbo weights and an unselected TTS
  backend, so a working CPU install reported `models_present: false`. It now
  checks the config's groups on the detected tier.

## [1.4.1] - 2026-12-03

### Fixed

- **The product name survives STT.** `KlangPipe`/`AIVoice` were absent from the
  shipped glossary and Whisper heard "ClangPyte"; both names now have canonical
  entries, so the glossary repairs the transcript and the brand is part of
  Whisper's initial prompt. `PiperText` is repaired to "Piper text" too.
- **Long sentences are no longer truncated by the rewrite budget.** A 30-word
  sentence was cut mid-clause at the 32-token cap; the default is now 96, and a
  rewrite that stops before the source's final sentence (the final content word
  is missing while the source ends a sentence) is rejected and the source is
  spoken instead.
- **Every model file is pinned by size and SHA-256.** Configs, tokenizers,
  vocabularies and the optional Spanish/Urdu Piper voices had no digest (or a
  stale size), so `aivoice download --only tts-extra` failed and a mirror could
  substitute them. `aivoice/download.py` now has one canonical fingerprint
  table for all 37 artifacts; downloads are hashed before the atomic rename and
  `tests/test_download_integrity.py` fails if any artifact lacks a digest.
- **`Pipeline.prepare()` is idempotent.** `process_file()` calls it too, so a
  warm pipeline reloaded and re-warmed every stage (seconds on CPU); a repeat
  call now returns immediately and only loads the LLM when a later call asks for
  it. `tests/test_pipeline_unit.py` covers both directions.
- **The real-model E2E gate now actually runs.** It skipped unless every
  optional artifact (GPU-only turbo, extra voices) was present, so the nightly
  job was green without running anything. It now requires only the configured
  models, and it measures a warm pipeline instead of adding the cold model load
  to the per-turn latency budget.

### Changed

- **The documented footprint now matches a default download.** A mid-tier CPU
  installs 2.4 GB (2.2 GiB) including the optional Kokoro backend; entry CPUs
  install 1.8 GB and GPU-ultra hosts 5.0 GB. The module docstring, README and
  benchmark/E2E docs previously claimed 1.6 GB / 0.95 GB, and a troubleshooting
  snippet used an unsupported comma-separated `--only` value.
- **Model pins live in `ARTIFACTS`.** The temporary `_FINGERPRINTS` overlay was
  folded into each entry, so size and SHA-256 have one home and cannot drift
  apart.
- **`aivoice doctor` checks only the current tier.** It no longer warns about
  GPU-only turbo weights or alternate LLM sizes that `aivoice download` does not
  install on this host.

## [1.4.0] - 2026-12-02

### Added

- **GPU-aware defaults**: `llm.backend: auto` resolves to the first local GPU
  (`n_gpu_layers = -1`) instead of always `0`, `stt.device` / `compute_type`
  default to `auto` (ctranslate2 -> `cuda/float16`), and `_cuda_available()`
  accepts `nvidia-smi`, so a driver-only host such as a Colab T4 counts as CUDA.
- **CPU fallback for a broken CUDA runtime**: the STT stage rebuilds on CPU/INT8
  once when the CUDA runtime cannot load - at model build or at the first decode
  - and only when the message names CUDA *and* a load failure, so genuine decode
  errors still surface instead of being retried on the CPU.
- **CUDA library discovery**: `aivoice/gpu_libs.py` finds torch's bundled
  `nvidia/*/lib` directories (plus `$CUDA_HOME` and `/usr/local/cuda`) and
  preloads the runtime with `RTLD_GLOBAL`; the STT and LLM stages both use it, so
  a venv install works on a GPU box without `LD_LIBRARY_PATH`.
- **Measured T4 numbers**: `docs/benchmarks/t4-2026-12-02.json` and the GPU
  section of `docs/BENCHMARK.md` record STT p50 98 ms at 96x real time (TTS is
  the p95 bottleneck), together with the `selftest`/`once` pipeline output.
- **Published llama-cpp-python wheels**: `.github/workflows/llm-wheel.yml` builds
  the engine once on `ubuntu-22.04` (CPU and CUDA) and attaches it to the
  `llm-wheel-v1` release with a `<sha256>  <file>` index. This is the only way to
  avoid a local compile, because both PyPI and the official index have no glibc
  binary. `scripts/install_system.sh` gains `--no-compile` (published wheel or a
  clear error, never a build), `--wheel-base URL` / `AIVOICE_LLM_WHEEL_BASE` for
  mirrors, and CUDA detection via `nvidia-smi` so a GPU box resolves the CUDA
  wheel without flags.
- **Simulated live call in CI**: `scripts/ci_sim_call.sh` drives the real VAD,
  denoise and queue threads from the simulated microphone (no models, ~5 s),
  fails on zero processed frames or a peak RSS above 2400 MB, and runs as the
  `sim-call` job on every push.

### Fixed

- **Default LLM weight that no download provided**: the shipped config named the
  gated Gemma GGUF while `aivoice download` fetches Qwen, so a fresh GPU box
  failed with `LLM not found`. The config, the docs and the troubleshooting
  snippet now all name `qwen2.5-1.5b-instruct-q4_k_m.gguf`.
- **Prebuilt wheel selection**: the CUDA-wheel matcher required an exact
  `-cp3XX-` tag and rejected the ABI-agnostic `py3-none-manylinux` wheels the
  index publishes (sending GPU hosts into a 5-20 minute compile), and it pinned
  the newest listed file even when its asset 404s. It now accepts those wheels
  and tries candidates newest-first.
- **Published-wheel path before the release exists**: the installer treats a
  missing `llm-wheel-v1` release as a normal state (cached probe, clear note,
  no compile by default) instead of a failure, and `--no-compile` exits non-zero
  with the Actions URL to run. The wheel workflow no longer attempts a CUDA
  build on a runner that has no CUDA toolkit - that build moves to
  `scripts/build_llm_wheel.sh --cuda` on a GPU machine - and it now honours the
  pushed tag instead of always publishing to `v1`. The simulated-call script
  prints its log on failure again (`cmd; status=$?` was unreachable under
  `set -e`). Details and the full review: [`docs/LLM_WHEEL.md`](docs/LLM_WHEEL.md).
- **Filler-heavy speech is rewritten instead of thrown away.** The rewrite
  fidelity guard counted spoken filler ("so um basically ... you know") as
  content the model had dropped, so exactly the utterances that need the LLM
  were rejected and the raw transcript was used instead. Coverage is now
  measured on content words (`strip_fillers`), inflections count as the same
  word ("was"/"were", "cost"/"costs", "buyed"/"bought"), and a small surplus
  of deletion is tolerated only when the source had filler to delete — a clean
  sentence that loses a clause or invents a detail is still rejected.

### Changed

- `llm.n_batch` defaults to 256 (was 64): prompt prefill is batched larger, which
  took the first gated turn from 2889 ms to 2468 ms to first audio on the 2-core
  box. Quality is untouched - only how the unchanged prompt is fed changes.
- **Rewrites are proven before they are spoken, without waiting for the last
  token.** `Pipeline._process_text` now holds rewrite tokens until the
  monotone coverage proof lands (`partial_rewrite_is_viable`), then streams from
  that token onward; a rewrite that never qualifies is replaced by the
  transcript before any audio is emitted, so spoken audio and the transcript can
  no longer disagree. Measured on the reference box with each mode in its own
  process: warm first audio 848 ms -> 693 ms for identical speech (first turn
  3099 ms -> 2711 ms), with `llm_gate_wait_ms` and the
  `llm_gate_released_early` counter recorded. Proof, measurements and the
  reproducer (`scripts/bench_rewrite_gate.py`):
  [`docs/REWRITE_FIDELITY.md`](docs/REWRITE_FIDELITY.md).
- LLM turns reuse the KV cache for the unchanged system prompt
  (`llm.cache_prompt`, on by default). The prompt is ~130 tokens and prefill is
  the fixed cost of every turn on CPU, so this trims latency without changing
  decoding, the prompt or the model. Measured on the 2-core reference box, 12
  rewrites per setting: mean warm turn 1.65 s -> 1.41 s. Decoding still
  dominates and the box is noisy (+-0.2 s run to run), so treat this as a
  ~15% trim, not a transformation.

### Added

- **`scripts/install_system.sh`**: the LLM engine is no longer a 20-minute
  compile by default. The installer reuses a `llama-cpp-python` wheel built by an
  earlier run, then tries a prebuilt wheel from the official llama.cpp index
  (libc-aware: the index's `linux_x86_64` 0.3.x wheels are musl builds and are
  rejected on glibc hosts), and compiles only as a last resort while keeping the
  wheel in `~/.cache/aivoice/wheels`. New flags: `--with-llm` (ensure the engine,
  compile if needed), `--llm-from-source` (force a compile), `--no-llm`,
  `--cache DIR`, `--jobs N`, `--dry-run`, and `--prepack DIR` which writes a
  portable offline bundle (dependency wheels for core, Piper and the LLM
  engine, the LLM wheel, model weights, `install-offline.sh`, `MANIFEST.json` +
  `sha256sums.txt`) that `--from-prepackage DIR` installs after verifying its
  checksums. The installer also records Gemma Terms of Use acceptance for
  `aivoice download` so a one-shot install completes unattended.
- **Simulated microphone** (`aivoice.audio.sim.SimulatedMic`): feeds a WAV or a
  locally synthesised 120 s cadence into the live pipeline at wall-clock pace,
  so the real VAD/denoise/STT/TTS threads run on a machine without `/dev/snd`.
- **`scripts/stress_simulated_mic.py`**: picks up a NOIZEUS-style `.wav`/`.zip`
  from `/content` (or synthesises audio), runs one or more concurrent mics, and
  enforces an RSS ceiling that stops the run before it is crossed. Exits 3 when
  the guard trips. Results in `docs/SIMULATED_MIC.md`.
- `Pipeline.start(capture=..., player=...)` and `Pipeline.feed_frame()` accept
  an injected source, which is what the harness uses; production device
  behaviour is unchanged.
- **Real NOIZEUS support** (`aivoice.audio.noizeus`): parses the published
  naming (`sp07_babble_sn5.wav`), carries the 30 reference sentences, computes
  WER with standard normalisation and downloads the archives on request.
  `--fetch-noizeus`, `--sentence`, `--stt-model` and `--wer-budget` make a
  corpus run reproducible; the harness exits 5 when the transcript misses the
  budget. Results in `docs/SIMULATED_MIC.md`.
- **Hardware-aware ceilings and admission control**: the harness derives the
  RSS ceiling from a RAM tier (4/8/16 GB), caps concurrent streams per tier, and
  only starts a stream when its model set fits under the ceiling. The guard now
  samples every 25 ms and trips a margin early.
- **Noisy-audio and thread tuning knobs**: `--vad-threshold`,
  `--min-silence-ms`, `--denoise-strength`, `--cpu-threads`, `--omp-threads`
  and `--pad-s`, so turn boundaries and thread headroom can be measured on a
  real corpus instead of guessed.

- **`aivoice glossary suggest`** (`aivoice/text/suggest.py`): mines saved
  utterances and transcript log lines for windows that scored just below the
  fuzzy auto-correct threshold and for repeated proper nouns the glossary does
  not know at all, ranks them by repetition, and prints the `variants` / new
  terms to add. It never edits the glossary; `--from`, `--min-score`,
  `--min-count`, `--limit`, `--no-new-terms` and `--json` shape the report;
  `--max-files` (default 5000) and `--max-mb` (default 256) bound or widen the
  scan. Weekdays and months are not reported as new terms.
  Windows overlapping an existing term/variant or a spelling the repair pass
  already fixes are excluded, and the tightest window per region wins.
  Mining is prefiltered: windows made only of corpus-filler words or English
  function words are skipped unweighted, canonical terms are indexed by
  character trigrams, and only trigram-close terms reach the similarity
  comparison. A scan is capped at 5,000 files, 8 MB per file and 256 MB total,
  and hitting a cap prints a note. The report now prints a scan summary (files,
  bytes, transcripts, skipped files, scored windows, elapsed) and `--json`
  entries carry `kind: "variant" | "new_term"`.
- **Animated README**: an isometric, animated SVG hero
  (`docs/assets/hero.svg`) plus a Mermaid architecture diagram, measured-at-a-
  glance table and stage-latency table. Every number links to the document that
  measured it.
- **TTS budget gate** (`scripts/bench_tts.py`): times the configured backend
  without opening an audio device and exits 3 (RTF), 5 (first clause) or 4
  (backend unavailable). Piper measures RTF 0.039 and a 148 ms first clause
  here, so Kokoro/command backends can be judged against a number instead of a
  feeling. Documented in `docs/BENCHMARK.md`.
- **Release preflight** (`scripts/verify_release.py`): checks pyproject
  metadata, license files, console script, `MANIFEST.in` coverage, the absence
  of weights/audio inside the package, and — when `dist/` exists — the wheel and
  sdist contents (LICENSE/NOTICE, entry point, Requires-Python). The `package`
  job in `ci.yml` runs it with `--require-artifacts` right after the build, so
  every pull request is gated on it.
- **TTS latency is a nightly gate**: `e2e.yml` runs `scripts/bench_tts.py`
  against the downloaded Piper voice before the real-model suite, with
  `max_tts_rtf` / `max_tts_first_clause_ms` dispatch inputs and the JSON report
  uploaded next to the WER and latency measurements.
- **Oracle Cloud Infrastructure backend** (`oci`): `_probe_gpu_backends()` now
  reports a fifth backend, `suggest_llm_backend()` ranks it below every local
  GPU (a remote round-trip costs latency on every token), and `--backend oci` is
  accepted. Detection requires an OCI config profile (`$OCI_CLI_CONFIG_FILE` or
  `~/.oci/config`) *plus* the SDK or CLI, because a bare client install with no
  credentials cannot offload anything; `AIVOICE_DISABLE_OCI=1` opts out.

### Changed

- **Clause-level TTS on the fast path.** The transcript is chunked into clauses
  before synthesis, so Piper starts on clause 1 while later clauses are queued:
  first audio for a four-sentence paragraph drops from 568 ms to 143 ms of
  synthesis. The LLM path already streamed this way.
- **Latency is measured from the last speech sample**, not from the VAD decision
  at the end of the endpointing window. Turn figures rise by ~250 ms and are now
  comparable to what a caller experiences; `stt_end_to_done_ms`,
  `stt_done_to_first_audio_ms` and `first_audio_to_submit_ms` split the turn so a
  regression is attributable. Tables report p50/p90/p95/p99, and
  `first_audio_to_submit_ms` is recorded once per utterance rather than once per
  clause.
- **Pre-allocated framing buffer** in the VAD path: no per-frame `concatenate`
  or slice allocation (1.19 µs → 0.59 µs per 32 ms block).
- **VAD warmup** at startup alongside whisper, Piper and the denoiser, so the
  first frame does not pay graph initialisation.
- **Endpointing is a fixed tail again.** An adaptive variant (shorter after
  steady speech, longer after hesitation) was prototyped and removed: on real
  8 kHz corpus audio it judged every clip hesitant, adding 100 ms instead of
  saving any, and a 150 ms trim clipped a trailing fricative.
  `min_silence_ms: 250` stays the validated 100 ms recommendation.
- **Rewrite generation budget scales with the input** (`3 × words + 8`, capped
  at `llm.max_tokens`). A short sentence no longer waits out the 32-token cap
  (~2.5 s worst case at 13 tok/s); translation keeps the full budget.
- **Backend probing no longer sits in front of the first turn.** Metal is read
  from `sys.platform` instead of `system_profiler SPDisplaysDataType` (1-3 s on
  a Mac), CUDA/ROCm use `pkg-config --exists` with a 2 s timeout, and OCI reads
  its config file instead of spawning the `oci` CLI (~1 s of interpreter
  start-up). The result is cached behind a real lock — previously a sentinel
  `object()` was documented as a lock and nothing was locked. Cold probe here:
  30 ms.
- **`--backend` now does something.** The flag set an attribute that
  `LlmConfig` never declared, so it was silently dropped after the doctor row.
  `llm.backend` is a validated field (`auto|cuda|rocm|vulkan|metal|oci|cpu`) and
  `Rewriter.load()` passes `n_gpu_layers=-1` for a local GPU, which is the
  offload that makes a GPU build faster. `oci` keeps layers local on purpose: a
  remote GPU has to serve the model itself, and the loader says so in one line.
- **`--backend` help text** lists `oci`.

### Fixed

- **Glossary masks survive an imperfect model.** `restore` now accepts the
  spellings a 1B model actually emits (`[T0]`, `[[T 0]]`, `[[t0]]`, full-width
  brackets) and removes a mask it never issued instead of speaking `[[T9]]`
  aloud. Terms in scripts without spaces (CJK/kana/hangul) are masked without a
  word boundary, and `_norm` keeps non-Latin text instead of erasing it.
- **A looping rewrite is stopped early.** A repeated 8+ character unit three
  times in a row ends generation before the token budget is spent on text that
  would be rejected anyway.
- **macOS virtual-device link** in `docs/TROUBLESHOOTING.md` pointed at a domain
  that does not serve BlackHole.
- **Free-RAM headroom was never actually read.** `_free_ram_mb()` fed
  `"  4135176 kB"` to `int()`, so every branch raised and the probe returned its
  hard-coded 1024 MB default on every platform; both branches also returned
  kilobytes as megabytes. It now parses `/proc/meminfo` by whitespace and
  reports real megabytes, or 0 when the OS does not expose it.
- **`_free_vram_mb()` invented a figure**: without `nvidia-smi` it reported the
  2662 MB ceiling as if it were measured VRAM. It now tries `nvidia-smi` then
  `rocm-smi` and returns 0 when neither answers, so the gate cannot budget
  memory the host does not have.
- **`headroom_budget()` contained a no-op scale**
  (`CEILING_MB * total_mb // CEILING_MB`, which is just `total_mb`) documented as
  proportional scaling. Removed.
- **The Gemma Terms gate did nothing.** `suggest_llm_backend(accept_terms=False)`
  had a documented CPU fallback that was an empty `pass`; it now returns `cpu`,
  so no backend loads Gemma weights before the Terms of Use are accepted.
- **`suggest_llm_backend()` docstring** now lists `oci` and states that the
  answer is a feasibility check, not a measurement.
- **`first_audio_to_submit_ms` was recorded once per clause.** A multi-clause
  turn produced several samples for one submit, skewing its p95; it is now
  recorded for the first clause only.
- **The last utterance of a call was dropped on stop.** The VAD flushed the
  in-progress utterance after STT had already exited on an empty queue, so it
  was never transcribed, never spoken and left no e2e latency sample. Stages
  now pass a shutdown marker down the chain and exit only when their upstream
  has finished; the same NOIZEUS clip scores identically across repeated runs.

## [1.3.0] - 2026-11-29

Commercial-hardening release: the code now records, gates and checks the things
a buyer's reviewer asks about, and the gaps that were tracked in
`docs/LAUNCH_READINESS.md` are closed on the engineering side.

### Added

- **`aivoice license`** and a `licensing` row in `aivoice doctor` report the
  licence position of the running install (GPL combined work vs MIT only).
  `scripts/install.sh --license-mode gpl|mit|auto` selects it at install time
  and records the choice in the install manifest; `requirements-core.lock` is
  the MIT-only dependency set.
- **Model terms gate (historical)**: removed in the Qwen migration. `aivoice download`
  now fetches Qwen 2.5 1.5B (Apache-2.0, ungated) without a terms prompt; the
  old `--accept-model-terms` flag and `licenses/model-terms.json` are gone.
- **`aivoice consent verify`**: the consent ledger is now an append-only,
  SHA-256 hash chain with revocation tombstones, and `verify` reports the first
  tampered or missing entry instead of trusting the file.
- **`aivoice privacy [--purge] [--include-consent] [--dry-run] [--json]`** shows
  what this install stores on disk and deletes logs, saved audio and transcripts
  on request. The consent ledger is only removed when `--include-consent` is
  passed.
- **`aivoice upgrade`** migrates an existing config to the current schema. The
  config carries `schema_version` (now `2`); a config written by a newer release
  is refused instead of silently misread, and migrations are textual so
  comments survive. A `.bak` copy is written next to the original.
- **`runtime.metrics_http`** serves Prometheus metrics on a loopback port while
  the pipeline runs, alongside the existing JSONL sink.
- **Single-instance guard**: a second `aivoice run`/`aivoice inbound` on the same
  data root exits with a clear message instead of publishing into the same
  virtual mic.
- **Device opens retry**: a capture device that is busy for a moment no longer
  aborts the run (`aivoice/audio/reconnect.py`).
- **Real-model end-to-end regression suite** (`tests/test_e2e_real_models.py`,
  `.github/workflows/e2e.yml`): downloads the real models on a schedule, runs a
  golden WAV through the pipeline and fails on word-error-rate and latency
  thresholds. It is off the pull-request path and skips when the models are
  absent.

### Changed

- **CI is reproducible and auditable**: every action is pinned to a commit SHA
  with Dependabot keeping them current; releases attach a Sigstore build
  provenance attestation; `main` also builds and pushes a container image to
  GHCR; a macOS job runs the non-audio tests and the wheel install.
- `aivoice doctor` reports `platform` as a warning, not a silent `ok`, when the
  virtual microphone is not available on that OS.
- Unexpected internal errors print one `error:` line with a `AIVOICE_DEBUG=1`
  opt-in traceback instead of a raw stack trace.
- `docs/BENCHMARK.md` carries the latency SLO and the numbers the end-to-end
  job enforces.

### Fixed

- A config edited by a newer release is rejected with an upgrade hint rather
  than parsed with fields silently dropped.
- Re-granting or revoking consent no longer collides with an earlier record for
  the same reference file.

## [1.2.0] - 2026-11-29

### Added

- **`scripts/install.sh`**: one-command Linux install. Detects `pactl`, a
  reachable audio server, `ffmpeg`, PortAudio and Python 3.10-3.13, prints the
  exact remediation for the local package manager instead of failing inside a
  traceback, installs the pinned runtime plus the `piper` extra into a private
  venv under `~/.local`, and writes the `aivoice` launcher. Supports `--check`,
  `--dry-run`, `--simulate`, `--prefix`, `--no-piper`.
- **`aivoice setup`**: first-run wizard that enumerates devices, prefers the
  virtual mic as the output target, synthesizes a real test phrase (rejecting
  silence), makes one real LLM call, validates the generated config and writes
  it atomically. Re-running is idempotent and preserves existing choices.
- **Headless mode**: `aivoice setup --simulate` uses a deterministic device
  probe and fake synthesis so the full first-run flow runs in CI and on machines
  with no microphone or PulseAudio.
- **Enforced consent gate** for the voice-cloning/reference-clip path
  (`aivoice/consent.py`): cloning backends refuse to load until a recorded
  acknowledgment exists for the exact reference audio and backend identity, and
  the synthetic-speech disclosure is emitted. `aivoice consent
  list|show|grant|revoke` manages the revocable ledger. Editing config cannot
  bypass it.
- `docs/SETUP.md`; CI jobs for the installer, the headless wizard and the
  consent gate.
- **Interactive paths are tested, not assumed**: `tests/test_interactive.py`
  drives `aivoice setup --simulate` and `aivoice consent grant` through a real
  pseudo-terminal (stdlib `pty`/`select`, no new dependency), covering typed
  answers, defaults, a second idempotent run, and negative/empty/EOF consent
  answers. The CI job that runs the consent gate prints the collected test IDs
  and fails if the selection is empty.

### Changed

- README quick start is now install -> `aivoice setup` -> run; the manual
  venv path is documented for contributors.
- The installer installs the pinned lock only. It no longer re-installs
  `requirements-piper.txt` afterwards, which could silently upgrade the TTS
  engine past the pinned version (`requirements-piper.txt` remains for manual
  and development installs).
- CI container job passes subcommands through the image entrypoint correctly
  (`--entrypoint` for plain binaries) and the release version check only
  applies to tag runs.
- Missing prerequisites now exit `2` on a plain install as well as with
  `--check`; before, the plain path exited `1` while the docs promised `2`.
- Ctrl-D (or Ctrl-C) at the `aivoice consent grant` prompt now refuses with
  `consent not recorded` and exit `1`; it used to raise `EOFError` and print a
  traceback.
- The README states the project identity: the repository is KlangPipe, the
  product and CLI are AIVoice (`aivoice`). Unifying the names is a separate
  decision.
- `docs/TROUBLESHOOTING.md` §13 documents the live-call tuning knobs (VAD
  endpointing, inbound endpointing, clause pacing, speaker-timbre worker
  thresholds) with their defaults and the symptom each one fixes.
- `scripts/install.sh --uninstall` removes the launcher, manifest and private
  venv, leaving the data root (config, models, consent records) untouched.
- Filesystem errors (permission denied, read-only data root) are reported as a
  one-line error with a hint instead of a traceback; `AIVOICE_DEBUG=1` restores
  the traceback for bug reports.
- The release workflow validates the artifacts it will publish (`twine check`),
  asserts every uploaded file exists, and scopes job permissions to what each
  job needs. The CI lint job now runs `actionlint` on every workflow file, so a
  broken workflow cannot land silently.

## [1.1.0] - 2026-11-29

Commercial-readiness release. No behavioural change to the audio pipeline.

### Added

- `LICENSE`, `NOTICE` and `THIRD_PARTY_LICENSES.md`, plus `docs/LEGAL.md`
  covering the GPL engine boundary, the Gemma flow-down obligations, voice
  licensing, consent and AI-disclosure duties.
- `legal/EULA.md` and `legal/PRIVACY.md` starting points.
- `SECURITY.md` with a threat model and disclosure process.
- `aivoice support` writes a redacted diagnostics bundle (no audio, no
  transcripts, no credentials) for support tickets.
- `aivoice packs install --sha256 HEX` pins a pack archive digest.
- Pinned runtime closure in `requirements.lock`; the container installs from it.
- CI now runs ruff, mypy, pytest with coverage, `pip-audit`, an artifact
  smoke-test and a container build; a tag-driven release workflow publishes
  checksums, an SBOM and (opt-in) PyPI artifacts.

### Changed

- **Default voice is now `en_US-joe-medium` (CC0)** instead of
  `en_US-lessac-medium`, whose training corpus is research-only and excludes
  commercial use of the resulting synthesis.
- `piper-tts` moved out of the core dependencies into the `piper` extra
  (`requirements-piper.txt`), so `pip install aivoice` stays permissively
  licensed. The default install therefore needs `aivoice[piper]` for Piper TTS.
- The container runs as an unprivileged user (UID 10001) with a healthcheck.
- `README` no longer describes language packs as "signed"; they are
  checksum-pinned and HTTPS-only.
- Language packs refuse `http://` URLs.

### Fixed

- Type errors across the pipeline, audio and CLI layers (mypy is now clean).
- Pack checksum and plain-HTTP handling; the cgroup CPU-quota parse no longer
  compares strings to ints.

## [1.0.0] - 2026-11-22

Initial release: denoise → STT → guard → LLM → TTS into a virtual microphone,
with push-to-talk, inbound translation, language packs, auto-profiles and
per-stage latency metrics.
