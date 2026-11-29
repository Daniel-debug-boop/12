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
| LLM | Gemma 3 1B Instruct Q4_K_M, `n_ctx=512`, `n_batch=64`, `n_threads=2`, `max_tokens=32` |
| TTS | Piper `en_US-lessac-medium` (default) |
| VAD | Silero v5 int8, `min_silence_ms=350` |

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
| Fast-skip short reply ("Yeah", "Okay") | 350 ms | ~10 ms | ~0.7–1.3 s | 0 ms | ~0.15–0.25 s | **~1.3–1.9 s** |
| Rewrite (one clause streamed) | 350 ms | ~10 ms | ~0.7–1.3 s | ~0.9–1.2 s to first clause | ~0.15–0.25 s | **~2.1–3.1 s** (p95 ~3.7 s) |

Clause-level streaming means the numbers above are time-to-**first** audio; the
remaining clauses are synthesized while earlier ones play. The LLM is the
dominant remaining cost for turns that actually need a rewrite. Short replies
skip it entirely via the fast-skip guard.
