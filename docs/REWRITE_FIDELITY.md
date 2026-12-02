# Rewrite fidelity: proving a rewrite before any of it is spoken

The LLM stage rewrites disfluent speech ("so um basically we was going…") into
clean sentences. A small 1B model on CPU sometimes summarises instead of
correcting, or invents detail, so every rewrite is checked against its source
before it is used. The rule that matters for correctness:

> **No audio from a rewrite reaches TTS before that rewrite is proven faithful.**
> If it cannot be proven, the raw transcript is spoken instead.

This note records the guarantee, how it is implemented, and the measurements
that back it up.

## The problem

Two failure modes are possible in a streaming design:

1. **Speak first, check later.** Tokens go to TTS as they arrive, then the
   fidelity check rejects the result — the listener already heard the bad
   rewrite while the transcript reported "fallback". Spoken text and transcript
   disagree, and there is no way to take audio back.
2. **Check first, stream never.** Buffer the whole generation, then check. Correct,
   but it throws away the reason the pipeline streams at all: first audio waits
   for the last token.

## The guarantee

Coverage is measured on **content words** (spoken filler stripped, inflections
matched through a small stem table). Its denominator is the source, which is
fixed, and its numerator only grows as more output arrives. Therefore:

```
coverage(prefix(output)) <= coverage(output)      for every prefix
```

So a partial that already reaches the threshold is a *proof* that the finished
rewrite cannot fail the same check. The pipeline releases audio at that point
and never revisits the decision. If the stream ends before the threshold is
reached, the complete candidate is checked once, and either spoken whole or
replaced by the transcript — still before any of it is emitted.

Consequences:

- A rejected rewrite can never be spoken: the only path that emits `source="llm"`
  chunks runs after a passing check.
- Nothing is held longer than necessary: audio starts at the token where the
  proof lands, not at the end of generation.
- The weaker "trimmed source" allowance (coverage ≥ 0.55 when the source
  contained filler to delete) needs the finished output to be certain, so it
  remains an end-of-turn decision — a rewrite that only qualifies there is
  spoken after the stream completes, never during it.

The gate lives in `Pipeline._process_text` (`mode == "rewrite"` branch) and uses
`aivoice.stages.llm.partial_rewrite_is_viable`.

## Measurements

Machine: 2 vCPU, 4096 MB, no GPU; Qwen2.5-1.5B Q4_K_M, greedy decoding, 2 threads.

### Gate vs. decide-at-the-end (controlled A/B)

Each mode in its own process (a shared process lets the first mode warm the KV
cache for the second), same source, real model, two repetitions of three turns
each. "Ungated" reproduces the previous behaviour by patching
`partial_rewrite_is_viable` to always return `False`. Spoken text is identical
in both.

| run | ungated first audio (warm turns) | gated first audio (warm turns) | gate wait |
|-----|---------------------------------:|-------------------------------:|----------:|
| 1 | 773, 878 ms | 670, 632 ms | 614–683 ms |
| 2 | 903, 839 ms | 703, 767 ms | 670–694 ms |

Warm mean: **848 ms → 693 ms** (about 18% earlier). First turn, which includes
prompt prefill: 3099 ms → 2711 ms. The gate releases ~230 ms before generation
ends on this sentence (gate wait ~650–690 ms against a ~920 ms turn), so the
earlier claim of a 29% win came from a same-process measurement and was too
optimistic.

### Simulated microphone, real models

`stress_simulated_mic.py --source <real speech wav> --pad-s 0.6 --mode full
--speed 1 --repeats 3 --llm`, with `llm.fast_skip.skip_if_grammatical=false` so
the rewrite stage always runs:

| metric | value |
|--------|------:|
| guard | 0.1 ms |
| STT (faster-whisper tiny) | 989–1141 ms |
| LLM first token | 396 ms |
| gate wait (first token → audio release) | 552 ms |
| LLM turn total | 1520 ms |
| TTS (Piper) | 273 ms |
| peak RSS | 1742 MB of the 2662 MB ceiling (65%) |
| peak CPU | 1.33 of 2 cores |
| counters | `llm_gate_released_early=1` |

Audio started ~970 ms before generation finished, and no `llm_rewrite_rejected`
counter was recorded.

### Current turn cost

Gated, warm, 2-core reference box with the shipped defaults (`n_batch=256`):

| stage | value |
|-------|------:|
| LLM first token | ~400 ms |
| gate wait (first token → audio) | ~610 ms |
| first audio, warm | 725–838 ms |
| whole rewrite turn | 840–1050 ms |
| first turn (prompt prefill) | 2468 ms (2889 ms at `n_batch=64`) |

A rewrite turn is therefore about one second on CPU once the model is warm. A
CUDA wheel from the `llm-wheel` release removes the prefill and decoding cost
that dominates this number; the gate, the prompts and the acceptance rules are
unchanged, so the quality contract does not move with the hardware.

## Reproduction

```bash
# gate decision is monotone and never optimistic
python -m pytest tests/test_llm.py::test_partial_viability_is_monotone_and_never_optimistic -q

# audio starts mid-stream, and a rejected rewrite never emits "llm" chunks
python -m pytest tests/test_pipeline.py -q

# the controlled A/B (needs the downloaded models)
python scripts/bench_rewrite_gate.py
```

`llm_gate_wait_ms` and the `llm_gate_released_early` counter are recorded by the
pipeline, so a deployment can confirm the gate releases early instead of
defaulting to end-of-turn.

## Related changes

- Filler-heavy speech is accepted: coverage is computed after `strip_fillers`,
  so the fillers a rewrite is supposed to delete are not counted as dropped
  content (`tests/test_llm.py`).
- Inflections (`was`/`were`, `cost`/`costs`, `buyed`/`bought`) match through a
  small exact stem table; unknown words still count as invented.
- `llm.cache_prompt` keeps the ~130-token system prompt's KV cache warm between
  turns: 1.65 s → 1.41 s mean warm turn over 12 rewrites on the same box.
