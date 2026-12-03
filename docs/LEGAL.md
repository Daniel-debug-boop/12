# Shipping AIVoice commercially

The code is MIT. A *product* built from it is not automatically MIT, because it
also contains a GPL speech engine, Gemma weights and a voice model. This page is
the decision record for those three, plus the privacy and consent obligations
that come with processing other people's voices.

> Not legal advice. This documents engineering facts so counsel can rule on
> them quickly.

## 1. Choose your GPL position before anything else

| Option | What you do | Consequence |
|---|---|---|
| **A. Ship under the GPL** | Distribute with `piper-tts` linked, publish corresponding source | Simplest and fully compliant; you cannot ship a proprietary binary |
| **B. Isolate the engine** | Run Piper as a separate executable over a process boundary, ship it unmodified, keep your code separate | Boundary is defensible but *unsettled*; get counsel sign-off and document it |
| **C. Replace the engine** | Use the Apache-2.0 Kokoro backend (`pip install -e '.[kokoro]'`, `--set tts.backend=kokoro`) or a licensed commercial TTS | Fully permissive product; costs latency (~1.0 RTF vs ~0.1) |

Do not ship a closed-source binary that imports `piper` and claim it is MIT.
That is the single largest legal exposure in the current codebase.

### Recorded engineering position

The code no longer leaves this implicit. `scripts/install.sh` records the mode it
installed (`license_mode` in `share/aivoice/install.json`), `aivoice license` and
the `licensing` row of `aivoice doctor` report which obligation the running
binary actually carries, and the two dependency sets are reviewable side by
side:

| Mode | Install command | Lock file | Engine |
|---|---|---|---|
| `gpl` (default, option A) | `bash scripts/install.sh` | `requirements.lock` | `piper-tts` (pinned) |
| `mit` (option C) | `bash scripts/install.sh --license-mode mit` | `requirements-core.lock` | none; use `--set tts.backend=kokoro` |

The default is option A because the default engine and voice already ship that
way; the MIT-only path exists so option C is one flag, not a port. **Confirming
which option the shipped product uses is still the owner's decision** -- the
engineering side is now unambiguous either way. Option B (process isolation)
is not implemented: it needs counsel sign-off before code is worth writing.

## 1a. Weight vs. engine/runtime licences

The licence statements above and in the downloader describe the *model weights*
only. Engine and runtime dependencies keep their own licences: Piper is
GPL-3.0-or-later, faster-whisper/CTranslate2 and llama.cpp are MIT, and the
Python packages follow their own terms. Shipping the weights under
MIT/Apache-2.0/CC0 does not relicense the engine.

## 2. LLM stack (now open)

The default LLM is Qwen 2.5 (Apache-2.0), shipped as GGUF (Q4_K_M). There are
no gated weights, no flow-down obligations and no acceptance gate. The legacy
Gemma 3 path and its terms gate have been removed.

1. flowing the §3.2 use restrictions into **your** end-user agreement as an
   enforceable provision and notifying downstream users;
2. giving every recipient a copy of the Gemma Terms;
3. marking modified files (the GGUF quantization is a modified file);
4. shipping the `NOTICE` file with the exact required sentence.

`NOTICE` already carries the required text. `legal/EULA.md` has the clause that
flows the Prohibited Use Policy down.

Watch the Prohibited Use Policy itself: it bans automated decisions in domains
affecting material rights (finance, legal, employment, healthcare, housing,
insurance, social welfare). Do not market the live-rewrite feature into those
workflows without reviewing that clause.

If any of this is unattractive, the `fast_call` profile and `passthrough` mode
run with no LLM at all — that is a fully permissive configuration apart from
the TTS engine. The Gemma obligations above apply only if you redistribute the
legacy Gemma weights; the default install ships Qwen 2.5 (Apache-2.0).

## 3. Voice licensing

The default voice (`en_US-joe-medium`) is CC0 across its whole training chain,
so it can ship without attribution.

If you add voices, check the **whole chain**, not just the model card's own
`License:` line. Piper's model cards label only the voice's direct dataset;
most older English voices are fine-tuned from the Blizzard 2013 Lessac corpus,
whose terms exclude commercial use. Piper publishes a
[commercial-use list](https://github.com/OHF-Voice/piper1-gpl/blob/main/docs/COMMERCIAL_USE.md);
anything absent from it needs a lawyer, not a guess.

## 4. Voices, consent and disclosure

The pipeline processes speech, and the optional `command` backend can perform
speaker-timbre conversion from a reference clip.

* Get explicit, recorded consent from anyone whose voice is used as a reference
  clip, and keep it on file.
* Disclose synthetic speech where it could be mistaken for a real person. Under
  the EU AI Act, synthetic audio is a transparency obligation; several US states
  have separate voice-likeness statutes.
* Never ship a preset built from a public figure.

## 5. Privacy

All inference is local; audio never leaves the machine unless a custom
`tts.command` / `expressive_worker_command` is configured to do so. Design
facts worth putting in a policy:

* microphone audio is processed in memory and is **not** persisted unless
  `runtime.save_wav_dir` is set;
* transcripts are printed to the terminal only, and are not written to disk by
  default;
* `logs/metrics.jsonl` stores timings and counters, not speech content;
* model downloads contact Hugging Face and GitHub on first run — the only
  outbound network traffic.

`aivoice support` builds a diagnostics bundle for support tickets and
deliberately excludes audio, transcripts, model weights and credentials.

`legal/PRIVACY.md` is a starting point, not a finished policy.

## 6. Release checklist

- [ ] GPL position chosen (A, B or C) and recorded — `aivoice license` and the
  `licensing` doctor row now report what the *build* actually carries, so the
  answer is verifiable rather than remembered
- [ ] `NOTICE` shipped and Gemma terms accepted by the recipient flow — the
  download gate records the acceptance (`licenses/model-terms.json`), but the
  flow-down of §3.2 into **your** EULA is still a legal task
- [ ] Every bundled voice checked against the commercial-use list
- [ ] EULA carries the Gemma use restrictions and an AI-disclosure clause
- [ ] Privacy policy published (`legal/PRIVACY.md` is a template; the technical
  statements in it are true of 1.4.1, including `aivoice privacy --purge`)
- [ ] `pip-audit` clean; SBOM attached to the release
- [ ] Release artifacts carry a build provenance attestation
  (`gh attestation verify`, see [SETUP.md](SETUP.md#verifying-a-release-artifact))
- [ ] Container image, if redistributed, respects the recorded GPL position
- [ ] `aivoice doctor` and `aivoice selftest` pass on the target platform
  (doctor now warns off Linux if the virtual mic is unavailable)
