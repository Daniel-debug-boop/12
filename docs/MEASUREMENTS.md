# Measurements on this machine

Everything here was run on the same shared 4 vCPU / 8 GB VM, CPU-only, real
LibriSpeech clips with seeded pink noise at 10 dB SNR, faster-whisper base.en
INT8, Qwen2.5-1.5B Q4_K_M and Piper medium. It is **not** a desktop CPU
result: the VM is contended, so absolute numbers are upper bounds for a modern
laptop and the *relative* numbers (cold vs warm, idle vs overload) are what the
governor thresholds are based on.

Reproduce with:

```bash
AIVOICE_ROOT=/tmp/aivoice-data python scripts/bench_pipeline_latency.py \
    --turns 10 --json logs/latency.json
AIVOICE_ROOT=/tmp/aivoice-data python scripts/bench_pipeline_latency.py \
    --turns 8 --load-cpu 3 --json logs/latency-overload.json
```

The model and corpus live outside this checkout when it is kept under a size
limit (`/tmp/aivoice-data` here).

## End-to-end first audio (speech end → first synthesised sample)

Measured inside `process_file`, not summed from stage timers.

| Condition | p50 | p95 | max | drift per turn |
|---|---|---|---|---|
| Idle machine | **1326 ms** | **1534 ms** | **1610 ms** | +10.7 ms |
| Three busy threads | 5872 ms | 9017 ms | 10330 ms | **+405.5 ms** |
| Busy threads + governor | 7275 ms | 9000 ms | 9323 ms | **−281.9 ms** |

The idle slope is nearly flat (+10.7 ms on 1326 ms), so **the output does not
become increasingly delayed over a long call** (10 turns; the turn-total slope
is −74 ms/turn). Under overload the *un-governed* pipeline accumulates
+405 ms of extra delay per turn: by the tenth turn the reply is already several
seconds behind.

The governor was then re-run **three times** on the same 8-turn overload
(three busy threads), after psutil was removed from the runtime:

| Run | First audio p50 | p95 | max | Drift/turn | Governor |
|---|---|---|---|---|---|
| 1 | 6100 ms | 6818 ms | 6914 ms | −201.3 ms | level 2 |
| 2 | 6092 ms | 7456 ms | 7501 ms | −335.7 ms | level 2 |
| 3 | 6349 ms | 7072 ms | 7108 ms | −191.8 ms | level 2 |
| mean | **6180 ms** | — | — | **−243 ms** | — |

All three slopes are negative: growth stops. p95 is 6.8–7.5 s against 9.0 s
un-governed. p50 is 6.1–6.3 s and does **not** improve over the single
un-governed sample (5.9 s): the governor removes accumulation and the tail,
not the contention itself p50. There is one un-governed overload sample and
three governed ones, so p50 is not a controlled comparison; the consistent
result is the drift sign and the p95 gap.

**Verdict on the three levels:** keep the governor, because drift +405 →
negative and p95 9017 → 6818–7456 ms are the outcomes the checks asked for.
But level 2 is reached in every run within seconds, so this overload only
proves that *skipping the LLM first, then the lean STT/denoise* is better than
nothing; it does not prove level 1 alone is enough. Test with one busy thread
before claiming the three-level split pays for itself; the evidence would
support two states if level 1 is never useful on its own.

CPU sampling and RSS no longer need psutil: `CpuMeter` reads `os.times()` and
`current_rss_mb` reads `/proc/self/status` (both standard library), with the
same 100 == one-core convention. `psutil` is gone from `requirements-dev.txt`.

Turn total (paste + rewrite + synthesis), idle: p50 1850 ms, p95 2731 ms, max
2826 ms. Warm first-audio p50 1344 ms.

## Cold versus warm

| | Idle | Overloaded |
|---|---|---|
| Cold `prepare()` | 5.5 s | 84.9–91.0 s |
| Cold first turn | 2.6 s | 12.4–15.4 s |
| Warm turn p50 | 1.47 s | 9.5–10.0 s |

Cold first turn is dominated by the one-time whisper/llama load; warm inference
is the number that matters per turn.

## Memory (RSS, current / kernel peak)

| Point | Idle run | Overloaded run |
|---|---|---|
| Startup (before models) | 86.4 MB | 86–87 MB |
| After cold load | 3238 MB | 3249 MB |
| After the long call | 3327 MB | 3332 MB |
| After `stop()` | 2400 MB | 2396 MB |
| Peak (high-water mark) | 3432 MB | 3435 MB |

The 2.4 GB retained after `stop()` is the Python heap and loaded libraries;
the model objects themselves are released (measured separately by
`scripts/bench_rescue_memory.py`: every rescue cache unloaded, freed references
and a 3.2 GB peak).

## CPU during continuous speech

| | Process mean (one core = 100 %) | Mean of machine | p95 | max |
|---|---|---|---|---|
| Idle | 252 % | 63 % | 344 % | 372 % |
| Overloaded | 168 % | 42 % | 331 % | 445 % |
| + governor | 199 % | 50 % | 366 % | 621 % |

The machine stays below saturation on average in the overload run because the
busy threads and the pipeline contend for the same cores without filling them;
the p95/max spikes are where latency grows. Sampling is `psutil` process
percent, divided by `os.cpu_count()` for the machine percentage.

## Denoiser on clean/high-SNR speech

From `scripts/bench_wer_corpus.py` (20 utterances / 301 words, base.en):

| Condition | none | spectral | RNNoise | DeepFilterNet |
|---|---|---|---|---|
| clean | 0.030 | 0.030 | 0.030 | 0.030 |
| +20 dB | 0.037 | 0.037 (no AGC) | 0.030 | 0.030 |
| gate always | 0.030 | **0.027** | 0.027 | — |

On clean speech the gate changes nothing (0.030 → 0.030) and on +20 dB without
AGC it changes nothing either (0.037 → 0.037); with AGC it recovers to 0.030.
Forcing the gate on clean speech costs accuracy (0.030 → 0.027 WER, a 10 %
relative regression) for 25 ms per 7.5 s utterance. That is why clean/high-SNR
speech is bypassed by default (`bypass_snr_db: 15`) and why the governor's
first denoise step is to turn it off.

## Overload behavior and restoration

`--load-cpu N` burns N threads in the same process; it is reproducible and not
thermal throttling. Baseline first-audio drift is +405 ms/turn. The governor
promotes only after 2 s over the high threshold (CPU ≥ 80 % of the machine or
first audio ≥ 4000 ms), two levels with 2 s each, and demotes only after 6 s
below the low threshold (CPU ≤ 55 % and first audio ≤ 2500 ms). A one-second
spike does nothing (hysteresis test). Level 1 keeps the words (no LLM) and
level 2 also uses beam 1 and raw frames; speech is never dropped. `stop()`
restores beam 2 and calls `release()`.

Not measured here: a real sound card (PortAudio is absent), thermal throttling,
and GPU inference. Those need the Windows 11/VB-CABLE machine in
[`HARDWARE_VALIDATION.md`](HARDWARE_VALIDATION.md).

## Installation and model delivery, in a clean prefix

Run on a fresh prefix (`/tmp/e-prefix`) with a private virtualenv, no system
audio assumed:

| Check | Result |
|---|---|
| Python detection | `/usr/bin/python3.12` (3.12.3), one supported interpreter |
| `scripts/install.sh --check` | exit 2, names the missing portaudio system package; no changes made |
| `scripts/install.sh --dry-run` | exit 2, stops before changing anything |
| `scripts/install.sh --simulate --prefix /tmp/e-prefix` | exit 0, venv + pinned requirements + wheel, verifies `aivoice 1.4.1` |
| Installed `aivoice doctor` before download | exit 1 (missing models, no sound card), 25 warnings |
| `aivoice download --verify --only stt` on the fresh root | exit 0, 16 artifacts, each `sha256 ok` |
| `aivoice setup --simulate --skip-llm --json` twice | exit 0 both times, same root, no manual repair |
| `aivoice selftest` | passed: TTS 893 ms, STT 14.2 s, LLM 4.1 s |
| `aivoice bench --repeat 5` | passed (stages; bottleneck p95 = STT) |
| `aivoice support -o …zip` | exit 0, a 5.3 KB bundle with no audio, transcripts, weights or credentials |
| `aivoice run --profile fast_call` / `accurate_rewrite` / `--mode passthrough` | models load (12.8–18.8 s), then exit 1: **`PortAudio library not found`** — no audio device in this container |

No GPU-only download was needed: `download --tier entry_cpu` selects the CPU
artifacts, `base.en` plus the int8 model is what loaded, and the CPU path is the
one measured above. LLM artifacts are skipped when `llm.enabled` is false
(`tests/test_download.py::test_a_disabled_backend_is_not_downloaded`). A custom model directory writes into the overridden `MODELS_DIR` and a
corrupted file raises `checksum mismatch` with the expected/got prefixes
(`tests/test_download.py`). Still unverified: the repeated interactive wizard
with real audio devices.
