# Third-party licenses

AIVoice's own source code is MIT (see [LICENSE](LICENSE)). This file records
what is *around* that code, because a commercial release ships more than the
code: an engine, model weights and voices.

> This is an engineering inventory, not legal advice. Have counsel review
> before selling a build.

## Runtime dependencies

| Component | Version (lock) | License | Commercial redistribution |
|---|---|---|---|
| numpy | 2.x | BSD-3-Clause | Yes |
| sounddevice | 0.5.x | MIT | Yes |
| soundfile | 0.13.x | BSD-3-Clause | Yes |
| soxr | 1.2.x | LGPL-2.1-or-later | Yes, keep it dynamically linked and replaceable |
| onnxruntime | 1.3x | MIT | Yes |
| faster-whisper | 1.2.x | MIT | Yes |
| huggingface-hub | 0.3x | Apache-2.0 | Yes |
| PyYAML | 6.x | MIT | Yes |
| tqdm | 4.7x | MPL-2.0 AND MIT | Yes |
| **piper-tts** (optional extra) | 1.8.x | **GPL-3.0-or-later** | Only under GPL terms (legacy engine) |
| **espeak-ng** (system package) | 1.5x | **GPL-3.0-or-later** | Only under GPL terms (legacy engine) |
| chatterbox-tts (optional extra) | 0.1.x | MIT | Yes (GPU recommended) |
| kokoro-onnx (optional extra) | 0.4.x | Apache-2.0 | Yes |
| llama-cpp-python (optional extra) | 0.3.38 | MIT | Yes |

## Model weights

| Asset | License | Notes |
|---|---|---|
| Qwen 2.5 (0.5B/1.5B/3B Instruct Q4_K_M) | Apache-2.0 | Default LLM; open weights, no gating |
| OpenAI Whisper (Faster-Whisper) | MIT | base / base.en / small.en / large-v3-turbo |
| Silero VAD v5 int8 | MIT | — |
| Silero VAD v5 int8 | MIT | — |
| en_US-joe-medium (Piper voice) | CC0 | Default voice; no attribution required |
| en_US-lessac-medium and descendants | Research-only dataset | **Not shipped, not cleared for commercial use** |
| Kokoro-82M ONNX + voices | Apache-2.0 | Optional |

## The GPL boundary (legacy, optional)

`piper-tts` is imported as a Python module by `aivoice/stages/tts.py`, and the
`espeak-ng` shared library performs phonemization. Importing a GPL library and
shipping the result makes the combined application a GPL work. That is why:

* the core `dependencies` list contains no GPL package, so `pip install aivoice`
  gives you a permissively licensed library;
* the engine lives in the `piper` extra (`pip install aivoice[piper]`);
* `docs/LEGAL.md` lays out the three shipping options.

`soxr` is LGPL-2.1-or-later. Keeping it as an unmodified shared library that
users can replace satisfies the LGPL; do not statically link it into a
proprietary binary without checking the terms.

## Keeping this current

`pip-audit -r requirements.lock` runs in CI, and the release workflow publishes
a CycloneDX SBOM with every tag. Regenerate the license inventory whenever a
dependency or model changes.
