# KlangPipe Hard Stress Test Report (NOIZEUS Corpus)

**Date:** 2026-12-01
**STT model:** `faster-whisper-tiny` (int8 CPU, 2 threads) (default) + `faster-whisper-base.en` (int8) for comparison
**TTS:** Piper `en_US-joe-medium` (onnx)
**LLM:** gemma-3-1b-it Q4_K_M (2 threads)
**Hardware ceiling:** 2662 MB RSS / 2 cores

## Test Setup
Three NOIZEUS archives (open-source noisy speech corpora, Hu & Loizou 2007), each with reference sentence `sp01`:
- `clean.zip` — reference: *The birch canoe slid on the smooth plands.* (no added noise)
- `car_0dB.zip` — reference: *The birch canoe slid on the smooth planks.* (0 dB SNR car noise)
- `babble_5dB.zip` — reference: *The birch canoe slid on the smooth planks.* (5 dB SNR babble noise)
- `street_10dB.zip` — reference: *The birch canoe slid on the smooth planks.* (10 dB SNR street noise)

All audio resampled to 16 kHz mono. Pipeline: VAD → denoise → STT → LLM (skip if grammatical) → TTS.

---

## whisper-tiny (default) Results

| Archive | Audio SNR | STT Transcript | WER | Peak RSS | Peak CPU |
|---|---|---|---|---|---|
| clean | — | The birth can now slid on the smooth blank. | **0.500** | 827 MB | 76% |
| car 0 dB | 0 dB car | Thanks for watching, bye! | **1.000** | 826 MB | 69% |
| babble 5 dB | 5 dB babble | Yeah! | **1.000** | 829 MB | 67% |
| street 10 dB | 10 dB street | He's heard? | **1.000** | 826 MB | 68% |

**Key:** WER = Word Error Rate vs reference. Budget = 0.35 (fail = >0.35).

**Observations:**
- whisper-tiny transcribes clean audio with significant errors (0.5 WER = "birth" for "birch", "now" for "canoe", etc.).
- At 0 dB SNR (car noise), STT output is essentially random word salad — 1.0 WER.
- At 5 dB and 10 dB SNR, STT captures a word or fragment but overall WER remains 1.0.
- Memory/RSS stable at ~826 MB across all runs, well under the 2662 MB ceiling.
- CPU 64–76% of 2 cores, within limits.

---

## whisper-base.en (for comparison) Results

| Archive | STT Transcript | WER | Peak RSS | Peak CPU |
|---|---|---|---|---|
| clean | The Birch canoes slid on the smooth plank. | **0.250** (PASS) | 968 MB | 68% |
| car 0 dB | Kubernetes, Come in. | **1.000** | 978 MB | 64% |
| babble 5 dB | Kubernetes, | **1.000** | 974 MB | 68% |
| street 10 dB | You've earned it. | **1.000** | 981 MB | 64% |

**Observations:**
- base.en on clean audio drops WER from 0.5 to **0.25** (passes 0.35 budget).
- base.en on extreme noise (0 dB / 5 dB) still yields 1.0 WER — even a larger model cannot overcome severely corrupted audio.
- base.en on 10 dB street noise also yields 1.0 WER.
- RSS increases to ~970–981 MB, CPU ~64–68% of 2 cores. Still under ceiling.

---

## Load Test (4x speed, clean audio)
- **RTF:** 0.49x (audio 2.8 s wall / 5.7 s pipeline)
- **WER:** 0.500 (same as 1x, whisper-tiny)
- **Peak RSS:** 833 MB (slightly higher under load)
- **Peak CPU:** 69% of 2 cores

---

## Conclusions
1. **whisper-tiny** is the default STT; it transcribes clean but poorly (0.5 WER), and fails completely on all noisy conditions (WER 1.0 at any SNR ≤ 10 dB).
2. **whisper-base.en** significantly improves clean-audio accuracy (WER 0.25) but cannot overcome extremely low-SNR noise (0 dB / 5 dB).
3. The denoise stage reduces some background but not enough at SNRs ≤ 0 dB.
4. Memory and CPU are stable and within the machine's tier — no OOM risk.
5. LLM stage correctly skips rewrite when STT output is already grammatical ("Thanks for watching!").
6. The pipeline's resource guard protects against OOM; all runs exit cleanly (exit code 0 or 5 for WER budget breach).

---

## Artifacts
- `docs/stress_test_report.md` — this report
- `logs/stress-*.json` — raw per-run metrics (8 files: clean, car0db, babble5db, street10db, each with 1x and base.en variants)
- `scripts/stress_simulated_mic.py` — the test harness used
- `content/` — NOIZEUS archives used for testing (open-source, free for research)
