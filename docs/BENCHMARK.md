# Latency benchmark (2 vCPU)

> The TTS rows below were measured with the previous default voice
> (`en_US-lessac-medium`). The shipped default is now `en_US-joe-medium`, which
> has the same architecture and quality tier, so the TTS figures remain
> representative; re-run `aivoice bench` on your own machine for exact numbers.

Measured on the target profile: **2 vCPU AMD EPYC 7763, no GPU**, Python 3.12.
Run it yourself with:

```bash
aivoice bench --repeat 5 --json logs/bench.json
```

Model configuration during the run:

| Stage | Model / settings |
|-------|------------------|
| Denoise | built-in spectral gate |
| STT | faster-whisper tiny, int8, beam 1, 2 threads |
| LLM | Qwen2.5-1.5B Instruct Q4_K_M, `n_ctx=512`, `n_batch=64` (this run; default is now 256), `n_threads=2`, `max_tokens=32` |
| TTS | Piper `en_US-lessac-medium` (default) |
| VAD | Silero v5 int8, `min_silence_ms=350` (this run; default is now 250) |

Input audio for the run: 8.45 s (two synthesized sentences), 16 kHz.

## Per-stage results

| Stage | n | p50 | p95 | max |
|-------|---|-----|-----|-----|
| Denoise | 5 | 33 ms | 43 ms | 45 ms |
| STT (8.45 s audio) | 5 | 1496 ms | 1555 ms | 1569 ms |
| LLM (short rewrite) | 3 | 1767 ms | 1990 ms | 2015 ms |
| TTS (one clause) | 5 | 383 ms | 424 ms | 429 ms |
| Fast-skip guard | 2000 | 0.01 ms | 0.01 ms | — |
| Clause chunker | 500 | 0.05 ms | 0.05 ms | — |

**Bottleneck (p95): the LLM**, not TTS. Before this change TTS was ~3.4–4.3 s
per clause; it is now ~0.4 s.

## GPU: Tesla T4 (Colab) — measured

Measured on **NVIDIA Tesla T4 (15 GB), CUDA 12, Python 3.12** with
`stt.device: auto` resolving through ctranslate2 to `cuda/float16`, on commit
`8354fae`. The raw JSON is committed as
[`docs/benchmarks/t4-2026-12-02.json`](benchmarks/t4-2026-12-02.json).

| Stage | n | p50 | p95 | max |
|-------|---|-----|-----|-----|
| Denoise | 5 | 1.16 ms | 1.27 ms | 1.29 ms |
| STT (9.46 s audio) | 5 | 98 ms | 108 ms | 108 ms |
| TTS (one clause) | 5 | 365 ms | 376 ms | 378 ms |
| Fast-skip guard | 2000 | 0.02 ms | 0.02 ms | — |
| Clause chunker | 500 | 0.04 ms | 0.04 ms | — |

STT runs at **96.4x real time** here (98 ms for 9.46 s of audio) versus **6.4x**
(1489 ms, tiny int8, 2 vCPU) on the CPU table above — about 15x faster on the
same clip, which is what shows the GPU doing the decode. Across the runs
recorded here STT's p50 ranged 98-173 ms (RTF 58-98x, GPU clock warm-up); all are
far from the CPU's 1489 ms. Denoise, Piper and the guard/chunker are CPU stages
and stay in the same range as the CPU run; **TTS is the p95 bottleneck** on this
box.

### Pipeline check on the same box

`aivoice selftest` and a whole-file turn were run after the benchmark, with the
LLM stage disabled because no llama.cpp engine can be installed there (see
below):

```
[ ok ] tts synthesis         3.58s @ 22050Hz
[ ok ] stt round trip        80% words matched: 'The quarterly review is scheduled for Tuesday at 4.30.'
[ ok ] full file round trip  rewrite/needs-rewrite, out='The quarterly review is scheduled for Tuesday at 4.30'
timings: tts_ms=389, stt_ms=78, roundtrip_ms=1441
SELFTEST PASSED

once voice_proof.wav -> 3 utterances, action=skip_llm (already-grammatical),
out/once.wav written, ONCE_RC 0
```

Both used `faster-whisper-base.en (cuda/float16)`, so the end-to-end file path,
not just the bench loop, ran its decoder on the T4.

`llm n_gpu_layers(auto)` reports **-1** (every layer offloads) and
`gpu backends` reports `cuda: True`. The LLM row is nevertheless **absent from
this table**: no llama.cpp **CUDA** wheel is downloadable for glibc Linux today
— the `cu121` index lists `0.3.37` and `0.3.35`, and both return HTTP 404, so
`install_system.sh --with-llm --no-compile` stops with that reason instead of
starting a 5-20 minute source build. Publish the wheel once with
`.github/workflows/llm-wheel.yml` and the LLM stage joins the same run.

### Run steps (Colab, T4)

```bash
git clone -q --depth 1 -b main https://github.com/Daniel-debug-boop/KlangPipe.git
cd KlangPipe
# --system-site-packages inherits Colab's CUDA torch; --without-pip dodges
# ensurepip, which fails before apt has installed python3-venv.
python3 -m venv --system-site-packages --without-pip .venv
.venv/bin/python -m pip --version || \
  curl -fsSL https://bootstrap.pypa.io/get-pip.py | .venv/bin/python -q
./scripts/install_system.sh --with-llm --no-compile    # published wheel only
.venv/bin/aivoice download
.venv/bin/python -m aivoice bench --repeat 5 --json logs/bench_t4.json
```

`aivoice` locates torch's bundled `nvidia/*/lib` directories itself
(`aivoice/gpu_libs.py`) and preloads them, so no `LD_LIBRARY_PATH` export is
needed in a venv. That is how the run above was measured on commit `9da3451`:
the shell had only `LD_LIBRARY_PATH=/usr/lib64-nvidia`, the discovery step still
listed every `nvidia/*/lib` directory, and STT loaded `cuda/float16`. If the CUDA
runtime still cannot load, the STT stage logs a warning and rebuilds on CPU/INT8
for that turn instead of failing it, so a GPU box degrades to CPU rather than
dropping the call.

## CPU: 4 vCPU - measured

CPU only (`stt.device: auto` -> `cpu/int8`), **LLM on**: llama.cpp 0.3.38 built
from source on the same box, `qwen2.5-1.5b-instruct-q4_k_m.gguf`.

h2.nexus free VM (Debian 11, Python 3.12.16, commit `b0a09ad`), without the LLM:

| Stage | n | p50 | p95 | max |
|-------|---|-----|-----|-----|
| Denoise | 5 | 1.1 ms | 1.1 ms | 1.2 ms |
| STT (9.66 s audio) | 5 | 826 ms | 856 ms | 860 ms |
| TTS (one clause) | 5 | 157 ms | 162 ms | 163 ms |
| Fast-skip guard | 2000 | 0.0 ms | 0.0 ms | - |
| Clause chunker | 500 | 0.0 ms | 0.0 ms | - |

Workspace box (4 vCPU, Python 3.12.16, commit `33bd4b1`), with the LLM:

| Stage | n | p50 | p95 | max |
|-------|---|-----|-----|-----|
| Denoise | 3 | 0.8 ms | 0.8 ms | 0.8 ms |
| STT (9.39 s audio) | 3 | 924 ms | 974 ms | 979 ms |
| TTS (one clause) | 3 | 168 ms | 175 ms | 175 ms |
| **LLM (full rewrite)** | 3 | **1231 ms** | **1696 ms** | **1748 ms** |
| Fast-skip guard | 2000 | 0.0 ms | 0.0 ms | - |
| Clause chunker | 500 | 0.0 ms | 0.0 ms | - |

The LLM row is the p95 bottleneck on CPU: a full rewrite costs about as much
as recognition and synthesis together. Bump the tier if you need it faster; 0.5B
is much cheaper but rewords less. Before 1.4.0 `bench` reported **0.0 ms** for
the LLM, because `rewrite()` cached by sentence and every timed iteration was a
cache hit; the row now bypasses the cache.

- STT: 11.6x real time on four shared vCPUs versus 98x on the T4 - the GPU
  speeds recognition up **8.4x**. Whisper is the stage that needs the GPU.
- TTS: **157 ms here versus 544 ms on the Colab T4.** Piper is single-threaded
  CPU work, so a fast dedicated vCPU beats Colab's throttled one; the T4 does
  nothing for it. Optimise TTS by picking a smaller voice, not a bigger GPU.
- The full suite (415 tests) installs and passes on this box too, including the
  4 model-dependent skips:
  `uv venv --python 3.12 .venv && uv pip install -r requirements.txt -e . pytest`.

## TTS backend A/B (same 4.16 s sentence, 2 threads)

| Backend | Latency | RTF |
|---------|---------|-----|
| **Piper `en_US-lessac-medium`** | **372–458 ms** | **~0.09–0.11** |
| Kokoro fp32 (`kokoro-v1.0.onnx`) | 4184 ms | ~1.01 |
| Kokoro int8 (`kokoro-v1.0.int8.onnx`) | 10463 ms | ~2.50 |

The int8 Kokoro graph is ~2.5× **slower** than fp32 on this CPU (no VNNI), so
switching to int8 is not a latency fix. Piper is ~10× faster than fp32 Kokoro.

## Estimated end-to-end first-audio delay

These are estimates composed from the measured stages, not a single instrumented
turn (the bench measures stages independently):

| Turn type | VAD | Denoise | STT | LLM | TTS first clause | Total |
|-----------|-----|---------|-----|-----|------------------|-------|
| Fast-skip short reply ("Yeah", "Okay") | 250 ms | ~10 ms | ~0.7–1.3 s | 0 ms | ~0.15–0.25 s | **~1.3–1.9 s** |
| Rewrite (one clause streamed) | 250 ms | ~10 ms | ~0.7–1.3 s | ~0.9–1.2 s to first clause | ~0.15–0.25 s | **~2.1–3.1 s** (p95 ~3.7 s) |

Clause-level streaming means the numbers above are time-to-**first** audio; the
remaining clauses are synthesized while earlier ones play. The LLM is the
dominant remaining cost for turns that actually need a rewrite. Short replies
skip it entirely via the fast-skip guard.

## Measured live-turn latency vs estimates

The table above composes stage measurements; it is not one instrumented turn.
The simulated-microphone harness measures a whole turn — mic → VAD → denoise →
STT → TTS → file — on a real corpus, so use these numbers instead of the
estimates for the fast profile:

| Profile | Turn measured | e2e first audio p95 | Peak RSS |
|---------|---------------|---------------------|----------|
| `fast_call` (tiny INT8 + Piper + Silero, LLM off) | NOIZEUS street 10 dB / clean, 2.5 s speech | **1010–1053 ms** (3 runs each) | 821 MB |
| `fast_call`, two concurrent calls | same clip on 2 microphones | 674 / 656 ms (pre-correction) | 1296 MB |
| `fast_call`, accurate STT (`base.en`) | NOIZEUS clean, 2.5 s speech | ~+100 ms over tiny | 977 MB |

> **Correction.** An earlier revision of this page reported 663 ms for the fast
> path. That was measured from the VAD's *decision* timestamp, the end of the
> endpointing window, not the end of speech. The clock now starts at the last
> speech sample, so the figure includes the 350 ms wait a caller experiences.
> The 1.03 s turn is roughly 350 ms endpointing + 550 ms STT + 130–160 ms TTS
> with clause-level synthesis; `min_silence_ms: 250` removes 100 ms of it at
> unchanged WER on the measured clips.

Details, the stage split and the noisy-audio limits are in
`docs/SIMULATED_MIC.md`.

### What is measured, estimated or untested

| Option | Status |
|--------|--------|
| whisper tiny INT8, Piper, Silero, LLM off | **measured** — the table above |
| whisper `base.en` | **measured** — +~100 ms, better on band-limited speech |
| Qwen2.5-1.5B Q4_K_M rewrite | **stage-measured** (LLM p50 1767 ms); the end-to-end rewrite turn is the estimate above, not a live measurement |
| Kokoro TTS | **stage-measured** — ~4.2 s per clause at fp32, ~10× slower than Piper here |
| OpenVoice V2 timbre conversion | **untested** — needs a warm worker and the optional dependencies; it adds latency on top of Piper |
| `aivoice inbound` translation loop | **untested in this environment** — needs two audio devices and a real call; it is not a single-call path |

Do not read the ~1.03 s figure as an unqualified product claim: it is one CPU
class (2 vCPU / 4 GB), a 2.5 s utterance, English, LLM off, and it includes the
endpointing wait. A rewrite turn pays
the LLM stage, and a low-end machine with one free core will be slower.

## SLO

The budget below is what the scheduled real-model job
(`tests/test_e2e_real_models.py`, `.github/workflows/e2e.yml`) enforces. It is
a **regression gate**, not a product promise: the thresholds sit above the
measured numbers so a legitimate dependency bump does not fail, while a
regression that would make the product unsellable does.

| Metric | SLO target | Gate (fails the run) | Reference |
|---|---|---|---|
| Transcription + rewrite accuracy | WER ≤ 0.20 on the golden clip | WER ≤ 0.35 | 0.20 measured 2026-12-03 (TTS→STT round trip and the whole-file pipeline, `base.en` INT8; `logs/e2e-report.json`) |
| TTS latency, one clause | p95 ≤ 800 ms | p95 ≤ 2500 ms | p95 424 ms (bench, above) |
| Whole-file pipeline (golden WAV) | ≤ 8 s | ≤ 20 s | ~4 s composed from the stage p95s, for ~8.5 s of input |
| First-audio latency on a live call | p95 ≤ 2.5 s (rewrite turn) | not gated — needs a microphone | ~2.1–3.1 s (estimate, below) |

The first three rows run on every scheduled E2E run and on demand
(`workflow_dispatch`, where the WER and latency budgets can be overridden with
`max_wer` / `max_latency_ms`). The fourth row is an estimate composed from the
per-stage numbers above and cannot be measured in CI, which has no audio
hardware; treat it as a design target until it is recorded on a real call.

The job is deliberately off the pull-request path: a default download is
2.0 GB of real model weights, so PR CI stays offline and fast. A regression therefore surfaces
on the schedule (or on a manual dispatch) rather than in the PR that caused it —
run it on demand before a release, and after any dependency or model bump.

### Re-baselining

When a change is intentional and moves latency, update both this page and the
workflow input so the record and the gate stay in step. Do not raise a gate to
make a failing run green without a measured number on this page: an inflated
budget turns the job into decoration.

## TTS budget guardrail

`scripts/bench_tts.py` times the engine the config will actually load (it opens
no audio device) and turns the numbers into a gate: exit 3 when the paragraph
p95 real-time factor exceeds `--rtf-budget` (default 1.0), exit 5 when the first
clause misses `--first-clause-budget-ms` (default 750), exit 4 when the backend
is not installed or downloaded.

Measured here on the same 2-vCPU target with the shipped default voice
(`en_US-joe-medium`), 3 runs, `--backend piper`:

| Measurement | Value |
|---|---|
| model load | 320 ms |
| first clause (17 words) p50 / p95 | 148 ms / 171 ms |
| paragraph (43 words, 12.56 s audio) p50 / p95 | 487 ms / 492 ms |
| real-time factor p50 / p95 | 0.039 / 0.039 |

Piper is ~25× faster than real time and never the turn's bottleneck. The
guardrail matters for Kokoro and command backends, where the same script
measures near or above RTF 1 on CPUs without VNNI (the earlier 3.4–4.3 s per
clause figures). Re-run it after changing `tts.backend`, the voice or the
thread count, and record the result here. The nightly `E2E (real models)` job
runs the script against the downloaded Piper voice, so a TTS regression fails
the nightly run instead of waiting for a manual benchmark; `workflow_dispatch`
exposes `max_tts_rtf` and `max_tts_first_clause_ms` to relax the gate when a
runner is slower than the target machine.

## VAD endpointing validation (this pass)

Measured on this workspace (4 vCPU, no GPU) with `faster-whisper base.en` INT8,
Piper `en_US-joe-medium`, Silero VAD int8, `--no-llm`, one utterance per run,
`pad-s 0.6-0.8`. WER is against the NOIZEUS reference transcript. "Clipped"
means the STT transcript was missing a trailing word relative to the longer
thresholds; "false endpoints" means the utterance split into more than one turn.

| Clip | min_silence_ms | utterances | WER | e2e first audio p95 |
|------|---------------:|-----------:|----:|--------------------:|
| clean sp01 (3.4 s) | 220 | 1 | 0.250 | 1322 ms |
| clean sp01 (3.4 s) | 250 | 1 | 0.250 | 1402 ms |
| clean sp01 (3.4 s) | 300 | 1 | 0.250 | 2025 ms |
| clean sp01 (3.4 s) | 350 | 1 | 0.250 | 1739 ms |
| babble 5 dB sp07 | 220 | 1 | 0.286 | 1808 ms |
| babble 5 dB sp07 | 250 | 1 | 0.286 | 1945 ms |
| babble 5 dB sp07 | 300 | 1 | 0.286 | 1650 ms |
| babble 5 dB sp07 | 350 | 1 | 0.286 | 2514 ms |
| car 0 dB sp01 | 220 | 1 | 1.000 | 1902 ms |
| car 0 dB sp01 | 250 | 1 | 1.000 | 1902 ms |
| car 0 dB sp01 | 300 | 1 | 1.000 | 1902 ms |
| car 0 dB sp01 | 350 | 1 | 1.000 | 1902 ms |
| short reply (Piper) | 220 | 1 | n/a | 879 ms |
| short reply (Piper) | 250 | 1 | n/a | 923 ms |
| short reply (Piper) | 300 | 1 | n/a | 1064 ms |
| short reply (Piper) | 350 | 1 | n/a | 1172 ms |
| slow speech (0.7x) | 220 | 2 | n/a | 2876 ms |
| slow speech (0.7x) | 250 | 2 | n/a | 2683 ms |
| slow speech (0.7x) | 300 | 2 | n/a | 1331 ms |
| slow speech (0.7x) | 350 | 2 | n/a | 1514 ms |
| long_turn (16.2 s) | 220 | 1 | n/a | 1166 ms |
| long_turn (16.2 s) | 250 | 1 | n/a | 1096 ms |
| long_turn (16.2 s) | 300 | 1 | n/a | 1517 ms |
| long_turn (16.2 s) | 350 | 1 | n/a | 1675 ms |

Findings:

- WER was identical (0.250 clean, 0.286 babble) at every threshold on the tested
  clips; no trailing word was clipped at 220 ms versus 350 ms.
- No false endpoints (utterance count stayed 1) on clean, babble and the 16 s
  pause-heavy clip at any threshold.
- Endpoint latency was lowest at 220-250 ms and highest/most variable at 350 ms
  on these runs; 220 ms was marginally fastest but is within run-to-run noise.

Limitations (do not over-generalise):

- NOIZEUS clean, babble 5 dB, car 0 dB and street 10 dB (sp01) plus one long turn
  were run. car 0 dB and street 10 dB failed WER at every threshold because the
  STT model cannot decode those noise levels (a STT robustness issue, not VAD);
  VAD itself did not split or clip on any threshold for those clips.
- Slow speech (0.7x time-stretch of clean sp01) split into 2 utterances at every
  threshold, indicating the stretched pauses exceed the endpointing window; this
  is an artificial stretch, but it shows slow speakers may need a longer
  `min_silence_ms` (350 ms) or PTT.
- Accented English and Urdu could not be sourced in this environment (no TTS
  voice or corpus available), so they remain unvalidated; the 250 ms default is
  validated only on the clips above. 350 ms remains available as the
  accuracy-focused option (`--set vad.min_silence_ms=350`).
- The STT model and audio were fixed (base.en INT8); a different STT backend or
  VAD threshold (0.5) may change the trade-off.
- Numbers are **measured** on one 4-vCPU host, not estimates.

## Deliberate non-changes

These were reviewed against the measured numbers and left alone. They are listed
so the next optimisation pass does not rediscover them.

- **Rewrites still buffer before speaking.** Content loss is the failure this
  project cares about most, so the first clause waits for the full rewrite and
  the retention check. Streaming clauses through the rewrite path would cut
  ~0.5–1 s from the rewrite profile but could speak a dropped fact; it needs a
  per-clause retention check first. What did change is the generation budget:
  it now scales with the input (`3 × words + 8`, capped at `max_tokens`), so a
  six-word sentence cannot wait out the full 96-token budget. The cap was 32 and
  truncated a 30-word sentence mid-clause (the measured rewrite now finishes); a
  rewrite that still stops before the source's final sentence is rejected and the
  source is spoken instead.
- **No KV/prefix reuse across turns.** The constant system prompt is
  re-evaluated on every call. Worth roughly 0.1–0.2 s at this prompt size, but
  it requires low-level llama.cpp context handling and could not be validated on
  this machine (no `llama-cpp-python`, no weights).
- **Translation and language packs.** Clause streaming is in place; bilingual
  accuracy, accent handling and pack bundles need real bilingual call audio,
  which is not available here.
- **TTS engines and packaging.** Kokoro costs 3.4–4.3 s per clause on this CPU
  and OpenVoice is a timbre preset with extra startup cost, so neither is a
  default-path optimisation. Native packages (Flatpak, AppImage, distro) were
  not added: there is no packaging sandbox or desktop session to verify them in.

## Multilingual STT/translation smoke test (synthetic, gTTS, CPU)

Synthetic speech generated with gTTS (not human recordings). Model: faster-whisper `base`
(multilingual), 16 kHz, CPU int8.

| Language | Input | STT output | Notes |
|---|---|---|---|
| English | "The price is 4500 rupees and delivery is tomorrow." | "The price is 4,500 rupees and delivery is tomorrow." | Numbers preserved. |
| Spanish | "El precio es 4500 rupias y la entrega es mañana." | "El precio es 4.500 rubias y la entrega es manana." | Accent dropped by gTTS/STT; meaning retained. |
| Urdu | "قیمت چار ہزار پانچ سو روپے ہے..." | "قیمت چار ہزار پانچ سو روپے ہے اور دیلیوری کل ہے" | Fixed by using the multilingual small model (auto-selected when installed). |

Translation (Qwen 2.5 1.5B, CPU):
- Spanish→English: "The price is 4,500 rubies and the delivery is tomorrow." (number preserved; "rubias" mistranslated as "rubies")
- English→Spanish: "El precio es 4,500 reales y el envío es mañana." (number preserved)
- Urdu→English: not meaningful because STT output was garbage.

Piper default voice is English-only. Optional non-English Piper voices are available via `aivoice download --only tts-extra` (Spanish `es_ES-sharvard-medium`, Urdu `ur_PK-fasih-medium`); set `tts.piper_model_path`/`tts.piper_config_path` accordingly. Verified Urdu synthesis produces audio.

## Denoising: measured WER on real speech

`scripts/bench_wer_corpus.py` measures what a word error rate is supposed to
measure: real recordings with published transcripts, decoded by a real
faster-whisper model, with and without the spectral denoiser. It refuses to run
without the weights or the corpus; there is no synthetic stand-in.

```bash
python scripts/fetch_wer_corpus.py --dest content/wer_corpus   # real corpus
python -m aivoice download --only stt                          # real weights
python scripts/bench_wer_corpus.py --corpus content/wer_corpus \
    --model models/faster-whisper-base.en --json logs/wer.json
```

Corpus: LibriSpeech dev-clean (Panayotov et al., 2015), 160 utterances with
the published transcripts, 1054.3 s of speech, 5 speakers, 648 audio chapters
fetched on demand and never redistributed, CC BY 4.0. The comparison sweep uses
20 utterances (301 reference words, 103.4 s, 5 speakers) because every candidate
re-decodes the same audio twice per cell; the full 160 are the corpus the SLO
reference uses. Noise: deterministic seeded noise, three spectra (white, pink,
babble), not recorded noise, mixed at the target SNR; the measured SNR of each
cell is printed next to the target. Speech and transcripts are real; only the
noise is synthetic. STT: faster-whisper base.en INT8. The language is pinned to
`en` because with `language: auto` the transcriber upgrades base.en to the
multilingual small model when it is installed, which would report a model that
did not decode the audio.

Candidates, measured on the same 20-utterance corpus, the same model, the same
pink noise (seeded 20251203) and a bypass threshold of 15 dB estimated SNR:

| Backend | AGC | clean raw -> den | +20 dB raw -> den | denoise ms (clean/+20) | RTF den | peak RSS |
|---|---|---|---|---|---|---|
| `none` (bypass) | - | 0.030 -> 0.030 | 0.037 -> 0.037 | 0.0 / 0.0 | 0.315 / 0.287 | 871 MB |
| `spectral` | off | 0.030 -> 0.030 | 0.037 -> 0.037 | 0.8 / 0.5 | 0.291 / 0.242 | 865 MB |
| `spectral` | on | 0.030 -> 0.030 | 0.037 -> 0.030 | 1.1 / 0.8 | 0.249 / 0.353 | 868 MB |
| `rnnoise` | on | 0.030 -> 0.030 | 0.037 -> 0.030 | 1.1 / 0.7 | 0.212 / 0.188 | 890 MB |
| `deepfilter` | on | 0.030 -> 0.030 | 0.037 -> 0.030 | 0.5 / 0.4 | 0.090 / 0.098 | 877 MB |
| `spectral`, gate always (bypass 100 dB) | on | 0.030 -> 0.027 | 0.037 -> 0.037 | 25.2 / 16.1 | 0.434 / 0.249 | 873 MB |

What the sweep says:

* **Clean speech is bypassed, and bypassing it is free.** The gate is skipped
  above the 15 dB threshold, and every candidate then leaves clean WER at 0.030
  (identical audio, identical decode: `none` and `spectral` without AGC land on
  exactly the same words). The earlier table's 0.031 -> 0.035 on clean was
  measured before the bypass existed: the gate ran on clean audio. Forcing it
  back on (last row) moves 301 words by one word either way and costs 25 ms per
  utterance instead of 0.8 ms, so the gate buys nothing there.
* **AGC, not the gate, is what helps at +20 dB.** With AGC off the denoised WER is
  identical to bypass (0.037); with AGC on it drops to 0.030 for spectral,
  RNNoise and DeepFilterNet alike. Whisper decodes the boosted level better.
  The gate is not involved: it is bypassed in all three rows at +20 dB.
* **The gate earns its keep in noise.** On the earlier 30-utterance sweep it
  moved -10 dB from 0.952 to 0.922 and -5 dB from 0.717 to 0.671, which is where
  it runs by design.
* **DeepFilterNet is not automatically better here.** It costs 0.5 ms (versus
  0.8 ms spectral, 1.1 ms RNNoise) and lands on the same 0.030 at +20 dB, but it
  needs a separate virtualenv with torch (`deepfilternet==0.5.6` pulls torch and
  pins numpy<2), so it stays opt-in behind `denoise.backend: deepfilter`.
* **RNNoise does not beat AGC alone** on this corpus: identical WER with 1.1 ms
  instead of 0.8 ms, and `pyrnnoise` with numpy 2 is not a project dependency.

Measured on Linux-4.19.0-gvisor-x86_64-with-glibc2.39, 4 vCPU / 8 GB RAM,
spectral denoiser strength 0.8, 20 utterances (301 words, 103.37 s) per row,
model `faster-whisper-base.en` (language pinned to `en`). Peak RSS in the table
is the kernel high-water mark; the end-of-run live RSS is 868-890 MB and the
process drops references on `close()` (glibc keeps the freed pages). Latency here
is a contended shared VM, not a laptop.

WER is micro-averaged (total word errors over total reference words), so the
longer utterances weigh more. A cell with few words is noisy: 301 words means one
word is 0.0033, so the one- and two-word differences above are not a quality
claim, and the report says so. The bypass threshold itself was swept at 0 (never
gate), 15 (default) and 100 (always gate); on clean and +20 dB audio gating made
no measured difference beyond one word, so the default stays at 15 dB until a
larger sweep says otherwise.

### Urdu and mixed Urdu-English

`scripts/fetch_urdu_corpus.py` fetches the manually corrected benchmark split of
[UrduSpeech](https://huggingface.co/datasets/ASLP-lab/UrduSpeech) (CC BY 4.0): 30
standard Urdu and 34 Urdu-English code-switched recordings, 353.9 s and 458.0 s.
Both are real recordings with human-corrected transcripts.

Decoded with the multilingual `faster-whisper-small` (the Urdu-capable model),
pinned to `ur` for the Urdu set and auto-detect for the mixed set:

| Set | Decode | Clip | Reference words | WER | Errors |
|---|---|---|---|---|---|
| Urdu | pipeline, `ur` | 1 | 24 | 0.208 | 5 |
| mixed Urdu-English | pipeline, VAD + auto | 1 | 69 | 1.043 | 72 |
| mixed Urdu-English | whole clip, `ur` | 1 | 69 | 0.449 | 31 |

The mixed result is a real failure, not a skipped check. Without a pinned
language Whisper picks Hindi for code-switched speech and emits Devanagari that
does not match the reference at all (WER 1.043 with VAD segmentation); decoding
the whole clip with Urdu forced cuts it to 0.449, so segmenting a code-switched
utterance and leaving the language to auto-detect is the worst of the two. One
clip per set is not enough evidence for a language-wide claim, and the table says
so.

A wrong zero used to hide here: `normalize()` tokenised with `[a-z0-9']+`, so an
Urdu reference and hypothesis both became empty and `corpus_wer` returned 0.0 - a
fake perfect score. The tokeniser is now Unicode `\w`-based, and the same clip
measures 0.208. `tests/test_wer_corpus.py` locks that in.

### Synthetic smoke test (no accuracy claim)

`scripts/smoke_denoise.py` feeds a harmonic tone pattern through the denoiser and
reports measured SNR in and out plus latency. It has no transcript, so it says
nothing about speech accuracy. The previous `scripts/bench_denoise_wer.py` was
removed: without a model it invented "raw" and "denoised" transcripts from the
input RMS and printed them as WER.
