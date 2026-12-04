# End-to-end pipeline checks

`scripts/pipeline_checks.py` drives every stage of the live pipeline — capture
framing (unit-tested), VAD, denoise, STT, glossary repair, fast-skip, LLM,
content validation, clause chunking and TTS — on fourteen required scenarios,
and prints `PASS`, `FAIL` or `SKIP` with the measured values. A `SKIP` means the
model or corpus is not on this machine; it never means the check passed.

Speech is real (LibriSpeech or UrduSpeech recordings) or synthesised by the
configured Piper voice, which each row labels. Nothing here invents a transcript.
Run it with the weights outside the project, e.g.:

```bash
AIVOICE_ROOT=/tmp/aivoice-data python scripts/pipeline_checks.py --json logs/pipeline.json
AIVOICE_ROOT=/tmp/aivoice-data python scripts/pipeline_checks.py --only english_conversation
```

| # | Scenario | What it must prove |
|---|---|---|
| 1 | English, ordinary conversation | real clip transcribed and answered with non-empty WAV |
| 2 | English with background noise | babble at 0 dB still transcribes |
| 3 | Quiet and loud speech | -30 dBFS and full-level clips both transcribe |
| 4 | Short replies: yes / okay / I understand | each short reply survives the VAD and fast-skip |
| 5 | Long sentence, multiple clauses | the reply keeps every clause (not cut after one) |
| 6 | Names, prices, dates, numbers | digits and prices survive; `KlangPipe` is repaired |
| 7 | Grammar rewriting | "I has went … buy 3 apple" becomes past tense |
| 8 | English to Spanish | the reply is Spanish, not the unchanged English |
| 9 | Urdu and mixed Urdu-English | real recordings decode with the multilingual model; WER reported |
| 10 | Empty audio, silence, unintelligible | no crash, silence is not transcribed as words |
| 11 | LLM unavailable or timing out | the turn still speaks the corrected transcript |
| 12 | TTS failure or missing model | a clear `StageError`, not silence or a crash |
| 13 | STT low-confidence rescue | the rescue model actually loads on noisy speech |
| 14 | Repeated calls without restarting | two consecutive turns both produce a reply |

Measured on 2026-12-04 (4 vCPU / 8 GB, base.en + Qwen 2.5 1.5B + Piper):

| # | Result | Evidence |
|---|---|---|
| 1 | PASS (11.0 s) | "The long drizzle had begun, pedestrians had turned up collars and trousers at the bottom." |
| 2 | PASS (2.3 s) | `AI Voice, KlangPipe.` transcribed through babble at 0 dB |
| 3 | PASS (9.1 s) | quiet peak 0.03 and full peak both transcribed |
| 4 | PASS (10.3 s) | all three short replies transcribed and answered |
| 5 | PASS (7.3 s) | both clauses of the long sentence kept in the reply |
| 6 | PASS (4.0 s) | `KlangPipe costs 4,500 rupees … 14 March at 9.30.` |
| 7 | PASS (4.8 s) | "I went to the market and bought 3 apples." |
| 8 | PASS (15.6 s) | "El precio es 4,500 rupees y el envío es mañana." |
| 9 | PASS (35.0 s) | Urdu WER 0.208 on the real clip; mixed WER 1.043 (VAD + auto), 0.449 (whole clip, `ur`) |
| 10 | PASS (10.2 s) | silence and noise: empty transcript, empty reply WAV |
| 11 | PASS (3.6 s) | `ModelMissingError` logged; the transcript is spoken, `reason=llm-unavailable` |
| 12 | PASS (2.4 s) | raising `StageError` reaches the caller |
| 13 | PASS (2.2 s) | rescue model loaded on noisy speech; glossary repaired `AI Voice` -> `AIVoice` |
| 14 | PASS (9.9 s) | two consecutive calls both produced a reply |

Two real bugs were found and fixed by the scenarios:

* **Translate mode never translated.** The fast-skip guard saw a grammatical
  English sentence and returned it unchanged, so `--mode translate` spoke English.
  `decide(force_rewrite=...)` now forces a rewrite in translate mode, and
  scenario 8 fails if the "translation" equals its transcript.
* **An LLM failure killed the turn.** A missing or crashed LLM raised out of
  `process_file`, dropping the utterance. The pipeline now logs it, counts
  `llm_failed`, and speaks the corrected transcript (`reason=llm-unavailable`).

Scenario 8 also proves the target language must be chosen: the prompt default is
English, so English->English is the identity. The check sets `Spanish`, restores
it afterwards, and asserts the output differs from the transcript.

These checks are not part of CI: they need the real weights and corpus, which CI
does not download. The failure paths (11, 12) and the translation guard are
covered without models in `tests/test_pipeline_unit.py`, `tests/test_guard.py`
and `tests/test_audio.py`.
