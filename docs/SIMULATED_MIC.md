# Simulated microphone: offline stress test

The live path begins at a PortAudio callback, so a CI runner, container or
Codespace without `/dev/snd` cannot exercise it. `aivoice.audio.sim` replaces
that callback with a paced thread and feeds the **real** pipeline threads
(VAD → denoise → STT → LLM → TTS → bounded queues).
`scripts/stress_simulated_mic.py` drives it, enforces a memory ceiling and
scores the transcript against the real NOIZEUS corpus.

```bash
python scripts/stress_simulated_mic.py --mode vad  --speed 8 --duration 300
python scripts/stress_simulated_mic.py --mode full --speed 1
python scripts/stress_simulated_mic.py --mode full --speed 1 --streams 2
python scripts/stress_simulated_mic.py --fetch-noizeus --content-dir content \
    --mode full --pad-s 0.8 --sentence sp26
```

Requires the runtime dependencies (`requirements-core.lock`) and, for
`--mode full`, `aivoice download --only vad --only stt --only tts`. `--mode vad`
needs no models.

## Audio source

Order used by `--source auto`:

1. the first `.wav` in `--content-dir` (default `/content`),
2. the first usable `.wav` inside any `.zip` there — a real NOIZEUS archive
   (`babble_5dB.zip`, `clean.zip`) or one you built yourself. From a noisy
   archive the noisy member is preferred, so denoise and VAD have work to do;
   `--sentence sp07` picks that sentence instead of always sp01,
3. otherwise a locally synthesised 120 s cadence: harmonic speech-like bursts,
   1.2–2.8 s pauses, a −52 dBFS noise floor and 50 Hz mains hum. Deterministic,
   no download, no corpus licence.

`--fetch-noizeus` downloads `clean.zip`, `babble_5dB.zip`, `street_10dB.zip` and
`car_0dB.zip` from the University of Texas at Dallas server into
`--content-dir`. NOIZEUS is free for **non-commercial research use**, is not
redistributed here, and should be cited (Hu & Loizou, 2007). Check its terms
before commercial use, and prefer the synthetic cadence for anything shipped.

`--pad-s 0.8` appends silence after the clip. Do this for corpus files: a WAV
stops the instant the sentence does, while a live call keeps streaming silence,
so without padding the turn ends on shutdown instead of on the VAD and the
latency figure includes process teardown.

`/content` is writable on Colab; on a locked-down container it is read-only, so
use the repository-local `content/` directory with `--content-dir content`.

## Scoring a real corpus

For a NOIZEUS file the harness prints the published reference sentence, the
recognised transcript and the word error rate, and writes them to `--json`.
`--wer-budget` (default 0.35) turns that into an exit code: **5** when the
transcript misses the budget, **3** when the memory guard trips, **4** on
timeout, **2** on a bad source.

## Resource guard

Two mechanisms keep a run under the host ceiling, because polling alone cannot:

1. **Admission control.** A pipeline costs ~650 MB (`--per-stream-mb`). A stream
   is only started when `current RSS + 650 MB <= ceiling`; otherwise it is
   refused and the report says why. This is the only reliable guard: once a
   model load starts inside onnxruntime, no watchdog can cancel it.
2. **A margin plus dense sampling.** The watchdog samples RSS every 25 ms and
   trips at `ceiling - margin` (10% of the ceiling, at least 128 MB). Streams
   start `--stagger-s` (2 s) apart so two model sets never load at once.

The default ceiling comes from the machine's RAM tier, never a fixed number:

| Host RAM | Tier fraction | Reserve for OS + call app | Ceiling |
|----------|---------------|---------------------------|---------|
| 4 GB | 65% | 1.4 GB | 2662 MB |
| 8 GB | 75% | 2 GB | 6144 MB |
| 16 GB | 80% | 3 GB | 13107 MB |
| larger | 85% | 3 GB | 85% of total |

`--ram-mb` overrides the tier, `--ram-frac` sets a fraction explicitly.

Concurrency is capped per tier as well (`stream_limit`): one pipeline on
2 cores / 4 GB, two on 4 cores / 8 GB, four up to 8 cores. `--streams` above the
cap is clamped with a printed notice; `--no-stream-clamp` opts out (the harness
is a load generator, not a dispatcher).

## Measured results

Host: Ubuntu 24.04 under gVisor, **2 vCPU, 4096 MB RAM, 0 swap, 8 GB workspace**,
no sound device, Python 3.12. Models: faster-whisper tiny INT8, Piper
`en_US-joe-medium`, Silero VAD int8. LLM off (Gemma needs the owner's separate
Gemma Terms acceptance and `llama-cpp-python`, neither in the default install).

### Real NOIZEUS, one live turn each (turn padded 0.8 s)

| Clip | VAD threshold | STT | WER | e2e first audio | Peak RSS |
|------|---------------|-----|-----|-----------------|----------|
| street 10 dB `sp26` | 0.5 | tiny | **0.000** (3 runs identical) | 657–676 ms | 821 MB |
| clean `sp02` | 0.5 | tiny | **0.000** | 671 ms | 821 MB |
| clean `sp01` | 0.5 | tiny | 0.500 | 648 ms | 822 MB |
| clean `sp01` | 0.5 | base.en | **0.250** | 716 ms | 977 MB |
| babble 5 dB `sp01` | 0.2 | tiny | 0.875 | 629 ms | 826 MB |
| car 0 dB `sp16` | 0.2 | tiny | 1.429 (`Thanks for watching!`) | 557 ms | 850 MB |

The per-sentence spread is the finding: `sp01` ("The birch canoe slid on the
smooth planks") is a known tiny-model miss even on clean audio — it hears
"birds can use lid" — while `sp26` and `sp02` are exact. `base.en` fixes `sp01`
and costs ~100 ms more. At 5 dB babble and 0 dB car the chain does not recover
the sentence; the car file produces a Whisper hallucination.

### Real NOIZEUS is 8 kHz telephone-band audio

NOIZEUS files are 8 kHz 16-bit PCM, upsampled to 16 kHz on load. That band
limit, not the pipeline, is most of the tiny-model error on `sp01`: the same
model reads the same sentence perfectly from 16 kHz speech. Do not treat these
WERs as the live-microphone accuracy; they are the hard, band-limited floor.

### Turn boundaries, denoise and VAD tuning

At 5 dB babble the default Silero threshold (0.5) keeps only a 0.74 s fragment of
a 2.8 s sentence, because the model's speech probability sits near 0.2 for most
of the file. Lowering it helps but does not save the turn:

| Setting | Speech kept (of 2.82 s) | WER |
|---------|-------------------------|-----|
| threshold 0.5 (default) | 0.74 s | 1.000 |
| threshold 0.35 | 0.90 s | 1.000 |
| threshold 0.2 | 1.60 s | 0.875 |
| threshold 0.35, `min_silence_ms` 600 | 1.48 s | 0.875 |
| threshold 0.35, denoise strength 0.9 | 0.90 s | 1.000 |

Conclusion: for noisy input, a lower `vad.threshold` (0.2–0.3) is what keeps
more of a phrase from being cut, and it is the only knob here that helped;
stronger denoise and longer silence windows changed nothing, and even 1.6 s of
this file is not enough for a correct transcript. Do not lower the threshold on
clean input without measuring — in quiet conditions 0.5 already segments a whole
sentence.

### Memory guard and admission control

| Scenario | Ceiling | Trigger | Peak RSS | Result |
|----------|---------|---------|----------|--------|
| One call, 4 GB tier | 2662 MB | 2396 MB | 821–850 MB | pass (31%) |
| 3 streams requested, 1200 MB ceiling, admission on | 1200 MB | 1072 MB | 825 MB | 1 refused, pass |
| 3 streams, 1200 MB ceiling, admission off | 1200 MB | 1072 MB | **1179 MB** | guard trip, exit 3 |
| Same, before this change (100 ms polling, trip at the ceiling) | 1200 MB | 1200 MB | **1599 MB** | 134% of ceiling |

The old guard overshot by 399 MB because it only noticed the ceiling after a
model allocation had started. With admission control the ceiling holds; with
admission disabled the guard still trips earlier (1179 MB, 98% of the ceiling)
instead of blowing past it.

### Threads, concurrency and latency

STT is the whole latency budget. On the 2 vCPU host, one turn of `street 10 dB
sp26` (2.5 s clip, padded):

| `stt.cpu_threads` / `OMP_NUM_THREADS` | STT p50 | Peak CPU | e2e p95 |
|---------------------------------------|---------|----------|---------|
| 1 / 1 | 832 ms | 1.08 / 2 | — |
| 2 / 2 | **525 ms** | 1.38 / 2 | ~670 ms |
| 0 (all logical cores, default) | 652 ms | ~1.40 / 2 | ~670 ms |

Explicitly setting `cpu_threads` to the core count does not beat the default,
and one thread costs ~300 ms. Leave the default alone; the run-to-run spread is
about ±20%, so do not tune on a single sample.

Two concurrent calls (2 vCPU / 4 GB, 3.3 s clip each, admission allowed them):

| Streams | Peak RSS | STT p50 | e2e p95 | WER |
|---------|----------|---------|---------|-----|
| 1 | 821 MB | 521 ms | 663 ms | 0.000 |
| 2 | 1296 MB | 534 / 521 ms | 674 / 656 ms | 0.000 / 0.000 |

Short clips overlap so little that two calls still look healthy; sustained
two-call load on 2 vCPU was measured earlier with the 120 s cadence at 1190 ms
STT p50 and 1522 ms e2e p95, and three calls at 1640 ms / 2128 ms. That is why
the tier caps this host at one call.

### Steady-state cost versus startup

A 2.5–3.3 s real clip reports wall RTF 0.3–0.4×, which looks alarming and is
not a real-time failure: ~5 s of the wall time is loading whisper + Piper before
the first frame is fed. The per-turn stage cost is denoise ~10 ms + STT
~530–650 ms + TTS ~70 ms, about 0.25× the audio duration. The 120 s cadence,
which amortises startup, runs at 0.96× RTF with 831 ms e2e p95 on one call.

The synthetic cadence is not speech, so tiny-whisper hallucinates a fixed phrase
on it (`Thanks for watching!`); use `--mode vad` when only the DSP tier matters
and a real corpus file when accuracy does.

### Last-utterance shutdown bug (fixed)

Scoring the same file repeatedly exposed a race: sometimes the transcript was
empty, sometimes exact, because the VAD flushed the in-progress utterance after
STT had already seen an empty queue and exited. The last turn of a call was
silently dropped — no transcript, no audio, no e2e sample. Stages now pass a
shutdown marker down the chain and only exit on an empty queue once the previous
stage has finished. The same clip now gives the same transcript 3/3 runs.

## GitHub Codespaces

A default 2-core Codespace has the same shape as the host above (2 vCPU, 8 GB,
no audio). Install and run:

```bash
python3 -m venv /tmp/venv && /tmp/venv/bin/pip install -r requirements-core.lock
/tmp/venv/bin/pip install piper-tts
/tmp/venv/bin/python -m aivoice download --only vad --only stt --only tts
/tmp/venv/bin/python scripts/stress_simulated_mic.py --fetch-noizeus \
    --content-dir content --mode full --pad-s 0.8 --sentence sp26
```

Codespaces has 8 GB, so its tier ceiling is 6144 MB and two concurrent calls fit
the memory budget; keep `--streams` at or below the core count for meaningful
latency.

## Reporting

Every run writes `--json` (default `logs/stress-sim-mic.json`) with the host
profile, source label, reference/transcript/WER, guard samples, admission
decisions, per-stream stage percentiles, barge-in counters and the output WAV
path. `out/` and `logs/` are git-ignored; attach the JSON to a performance
regression report.
