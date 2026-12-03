# Troubleshooting

This page collects the most common failure modes and their fixes. If you get a
new error, first run `aivoice doctor` — it prints a checklist of the environment
and model integrity.

---

## Platforms

**Linux (PulseAudio / PipeWire) is the primary, fully-tested target** — the
virtual microphone (`AI_Virtual_Mic` sink + `AI_Clean_Mic` source) is a
PulseAudio module and everything in `scripts/` assumes a `pactl`-compatible
server.

**macOS.** Capture and playback work via PortAudio/CoreAudio out of the box
(`aivoice run`, `aivoice once`, `aivoice say`). What does *not* exist natively
is the virtual microphone — macOS has no equivalent of a PulseAudio null-sink.
You need a virtual audio device, e.g. **[BlackHole](https://existential.audio/blackhole/)**
(or a third-party loopback): install it, then point the output at its device:

```bash
aivoice run --output-device "BlackHole"
# in Zoom/Discord/Meet select "BlackHole 2ch" as the microphone
```

**Windows.** Run the whole thing inside **WSL2 (Ubuntu 24.04)** — that is the
recommended path and is exactly the tested target. Inside WSL2, audio needs a
host `pulseaudio` (or PipeWire) you can reach from the VM; the simplest setup
is to run the live pipeline where PulseAudio lives. For pure file processing
(`aivoice once in.wav`) WSL2 needs no audio server at all:

```bash
./scripts/install_system.sh --skip-models   # then `aivoice download`
aivoice once in.wav -o out.wav
```

There is no native-Windows installer because PortAudio virtual-sink routing and
the `pactl` scripts do not map onto Windows. If you only need the models to run
elsewhere, copy the `models/` directory (see Data root below) — the checksums
are what matter, not the path.

## First-install preflight

Run the doctor from the same virtual environment you use for AIVoice:

```bash
source .venv/bin/activate
aivoice doctor
aivoice devices
```

`aivoice doctor` distinguishes missing required models or Python packages from
optional backends. Its details include the next command for missing model files,
the LLM source build, unavailable PulseAudio/PipeWire, and configured devices
that are not present. Warnings do not prevent using another configured profile.

The default installer does not compile `llama-cpp-python`. The fast-call profile
and denoise-only passthrough need no LLM package:

```bash
aivoice run --profile fast_call
aivoice run --mode passthrough
```

Accurate rewrites need the Qwen LLM model and `llama-cpp-python`; opt into the
potentially 5–20 minute CPU source build explicitly:

```bash
./scripts/install_system.sh --with-llm
aivoice download --only llm
aivoice doctor
```

If that build fails, check that Python is 3.10–3.13, CMake and a C++ compiler
are installed, and enough RAM and disk are available. The install output
includes the compiler error; fix that error before retrying. Do not retry the
build just to use fast-call or passthrough.

## Audio server or devices missing

For Linux live audio, first confirm the audio server is reachable, then create
and inspect the virtual microphone:

```bash
pactl info
aivoice devices
aivoice route on
aivoice route status
```

If `pactl` is missing, install `pulseaudio-utils` or `pipewire-pulse`. If it
cannot connect, start the user's PulseAudio/PipeWire session and retry; running
the installer as root or under `sudo` cannot access a different user's audio
session. If a physical mic or speaker is missing from `aivoice devices`,
reconnect/unmute it, check OS permissions, and inspect
`pactl list short sources` / `pactl list short sinks`. Select the exact listed
name with `--input-device` or `--output-device`. The social app should use
`AI_Clean_Microphone` as its mic while AIVoice writes to `AI_Virtual_Mic`.

---

## 1. PulseAudio connection refused

```
Connection failure: Connection refused
pa_context_connect() failed
```

**Fix:** Start PulseAudio:

```bash
pulseaudio --start --exit-idle-time=-1
```

You only need this once per container/session. If PulseAudio is already running
but under PipeWire, you may need:

```bash
wireplumber --start
```

or (minimal):

```bash
pipewire
pipewire-pulse
```

You can verify it works:

```bash
pactl info > /dev/null && echo "OK"
```

---

## 2. SoundDevice can't open the capture device

```
sounddevice.PortAudioError: invalid input parameters.
```

**Fix:** List devices and confirm the name:

```bash
aivoice devices
```

If you see a PulseAudio source (e.g. `FakeMic.monitor` or `AI_Clean_Mic`), use
that as `input_device`:

```bash
aivoice run --input-device "FakeMic.monitor"
```

If your physical mic isn't listed, check it with `arecord -l` and `pactl list
short sources`. Make sure it's not muted in alsamixer or PulseAudio.

---

## 3. Virtual mic not visible to Zoom/Discord

The virtual sink/source are PulseAudio modules, so they live in the PulseAudio
server's namespace. Make sure:

1. `bash scripts/virtual_mic.sh on` was run and printed `created sink AI_Virtual_Mic
   ...` and `created source AI_Clean_Mic ...`.
2. `aivoice route status` shows `on` for both sink and source.
3. In Zoom/Discord/Meet/Waydroid you select **"AI_Clean_Microphone"** (that is
   the source name). The output goes to the virtual sink — select your normal
   headphones/speakers as usual.

If the sink/source disappears after a reboot, re-install the systemd user
service:

```bash
bash scripts/virtual_mic.sh service-install
```

---

## 4. Models download fails or checksum mismatch

**Fix:** Re-download and re-verify:

```bash
python -m aivoice download --force --verify
```

If the download keeps failing, the network may block Hugging Face. Try a proxy
or download manually:

```bash
wget --no-check-certificate \
  https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf \
  -O models/qwen2.5-1.5b-instruct-q4_k_m.gguf
wget \
  https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1/kokoro-v1.0.onnx \
  -O models/kokoro-v1.0.onnx
wget \
  https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1/voices-v1.0.bin \
  -O models/voices-v1.0.bin
sha256sum models/qwen2.5-1.5b-instruct-q4_k_m.gguf \
  models/kokoro-v1.0.onnx \
  models/voices-v1.0.bin
```

The expected hashes:

```
Qwen 2.5 1.5B:   6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e
Kokoro ONNX:     beb0d1848dee9a49da392cc3df26958d46cfa35d321edf434f52949153f0df3a
Voices:          bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d
```

If you have **disk space issues** (a default Piper config downloads 2.0 GB;
`tts.backend: kokoro` swaps Piper's 63 MB for 354 MB), `--only` takes one
group at a time; there is no comma-separated form:

```bash
python -m aivoice download --only vad
python -m aivoice download --only tts
python -m aivoice download --only llm
python -m aivoice download --only stt   # all four Whisper variants, ~0.9 GB
```

The STT group is required for `aivoice run` and `aivoice once`; only
`aivoice say` works without it. If 148 MB is enough, keep
`models/faster-whisper-base.en` and delete the `tiny`, `base` and `small`
directories, then point both `stt.model` and `stt.rescue_model` at it.

---

## 5. selftest / once fails on Silero short-frame error

```
Pad reflect: post-pad (64) exceeds maximum allowed (31)
```

**Fix:** This happens when the test WAV length is not a multiple of 512 samples
(30 ms @ 16 kHz). The Silero VAD code now pads the last frame silently. You
should not see this any more after the `aivoice/audio/vad.py` fix.

If you still see it, make sure you downloaded the model:

```bash
python -m aivoice download
```

---

## 6. LLM Q4_K_M takes > 10 s per turn

This is **normal on 2 vCPU** without AVX-512. The model runs at roughly 13
tokens/sec when warm. Cold starts are slower because the first few tokens pay
the `use_mmap` + `use_mlock` overhead.

**What you can try:**

* Add more threads: `--set llm.n_threads=4`. But the 2-core container only has
  ~13 tok/s regardless — adding threads just yields context-switch overhead.
* Use `aivoice run --profile fast_call` to bypass the LLM while retaining STT and
Piper. Use `aivoice run --mode passthrough` for denoising only (no STT or TTS).
* Upgrade to a machine with 4+ physical cores or a GPU.

**RTF ~1.1x** — each second of audio takes ~1.1 s of wall-clock time. That is
the real-world limit on this hardware.

---

## 7. TTS "Real-time factor" (RTF) > 1.5

TTS used to be the second-biggest bottleneck after the LLM. Piper medium is the
default and runs at RTF ~0.1 (a clause in ~0.4 s); Kokoro fp32 is RTF ~1.1 and
Kokoro int8 is RTF ~2.2 on CPUs without VNNI.

Check your own backend before blaming the config — the script loads the engine
the config will use, needs no audio device, and exits non-zero when it cannot
keep up:

```bash
python scripts/bench_tts.py --backend piper --runs 5
python scripts/bench_tts.py --backend kokoro --rtf-budget 1.0 --json logs/tts.json
```

**Fixes:**

* Use the default Piper voice (`tts.backend: piper`). Run `aivoice download` if
  `models/piper/en_US-joe-medium.onnx` is missing; the code falls back to
  Kokoro only if Piper is unavailable.
* If you prefer Kokoro, keep fp32 (`tts.backend: kokoro`, model
  `kokoro-v1.0.onnx`) and pin `tts.n_threads: 1` — int8 is slower on CPUs
  without VNNI.
* Set `tts.speed: 1.0` — slower speeds may be slower to compute, not just more
  frames.
* If you installed DeepFilterNet separately, enable it and set
  `denoise.backend: deepfilter` (but expect numpy<2 conflicts).

---

## 8. Inbound translation captures itself (audio loop)

When you run `aivoice inbound`, it monitors the default sink monitor. If your
output device feeds back into the same monitor, the translation is captured
again and you hear yourself echoed back.

**Fix:** Make sure the **output sink** (headphones) and the **input source**
(monitor of the *other* sink) are different. If you only have one device:

```bash
# Disable inbound translate (just echo transcript)
aivoice inbound --no-translate

# Or set your headphones as the output and a different monitor as input
aivoice inbound --output "alsa_output.pci-0000_00_1b.0.analog-stereo"
```

Check: `pactl list short sources | grep monitor` and `pactl list short sinks`.

---

## 9. Packs not loading

After `aivoice packs use my-pack`, the config may not change if:

* The pack's `pack.json` has keys outside `_ALLOWED` — they are silently ignored.
* There's a syntax error in `glossary.json` — the pack loads but the glossary
  is skipped.
* The pack was installed into a non-default directory — `aivoice packs list`
  shows where each pack lives.

**Fix:**

```bash
aivoice packs list           # check the active pack
aivoice doctor               # verify nothing is broken
```

---

## 10. Python 3.14 "too new" import errors

The project requires `>=3.10,<3.14`. On 3.14:

* `llama-cpp-python` prebuilt wheels stop at v0.3.19 (too old for Qwen 2.5).
* Kokoro is optional; if selected, `kokoro-onnx>=0.4.9` requires `numpy>=2.0.2`,
  within this project's `numpy>=2.0,<3` range.

**Fix:** Pin to Python 3.12 if you can:

```bash
# in a Docker or venv:
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -U pip
python3 -m pip install setuptools==72 "numpy>=2.0,<3" ...
```

If you must use 3.14, you will need to **build** `llama-cpp-python` from source
with the latest `cmake` and `pybind11`, and possibly rebuild `onnxruntime`.

---

## 11. Bad audio quality / "garbage" output

Possible causes:

* **Sample-rate mismatch:** models expect 16 kHz. If your mic is 48 kHz, the
  resampler adds artefacts. Verify: `pactl list sinks` and `pactl list sources`
  should show 16 kHz for the virtual sink source.
* **No denoising:** If the mic is near a fan, the spectral gate should help.
  Set `denoise.strength: 0.9` for aggressive cleaning.
* **LLM drops names/numbers:** The glossary is the safety net — check that the
  price/name appears in `config/glossary.json`. If not, add it.

Kokoro is not loaded or downloaded by the default Piper setup. To use it
explicitly, install `pip install -e '.[kokoro]'`, fetch its 354 MB model bundle
with `aivoice download --only kokoro`, then set `tts.backend: kokoro`. Piper
does not fall back to Kokoro when its model or package is missing; `aivoice
doctor` points to the missing Piper dependency instead.

---

## 12. Missing commands / subcommands

If `aivoice <cmd>` says "there is no such subcommand", make sure the package is
installed in development mode:

```bash
pip install -e .
```

If that doesn't help, check the version:

```bash
aivoice --version
# should say aivoice 1.4.1
```

If it says "no such command", the entry point may be mis-configured in
`pyproject.toml` — the `aivoice.cli:main` function must be registered under
`[project.scripts]`.

## 13. Tuning for natural speech in a live call

These rough edges only appear when you speak normally into a real call. Every
knob below is a real config field (`aivoice config` prints the effective
values); none of them is guessed at runtime. Override one for a single run with
`--set key=value`:

```bash
aivoice run --profile fast_call --set vad.min_silence_ms=250
```

| Symptom while speaking | Knob | Default | Effect |
|---|---|---|---|
| Sentences get cut off before you finish, or long pauses split them | `vad.min_silence_ms` | `350` | Silence needed to end an utterance; raise for slow speakers, lower for snappy replies |
| Background noise keeps the mic "open" | `vad.threshold` / `vad.hysteresis` | `0.5` / `0.15` | Raising the threshold makes speech detection stricter; hysteresis is the dead-band that stops chatter |
| Very short replies are dropped | `vad.min_speech_ms` | `250` | Minimum voiced audio before an utterance counts |
| The first word of a reply gets clipped | `vad.pre_roll_ms` | `300` | Audio kept before speech onset |
| Very long monologues never get translated | `vad.max_utterance_s` | `20.0` | Hard cap; the utterance is flushed at the limit |
| Inbound (monitor) translation keeps splitting itself | `inbound.min_silence_ms` | `300` | Independent endpointing for the monitored stream |
| Audio starts late, or sounds choppy mid-sentence | `tts.first_chunk_min_chars` / `tts.max_chars` | `12` / `240` | Smaller first chunk starts speaking sooner; `max_chars` bounds synthesis quality |
| CPU spikes and latency jumps on longer sentences | `tts.expressive_min_cores` / `tts.expressive_min_chars` | `4` / `80` | The optional speaker-timbre worker only runs on speech above both thresholds; raise `min_chars` to keep it off mid-call |

Push-to-talk ignores `vad.min_silence_ms` entirely — release finalises the
utterance immediately, which is the right choice when endpointing feels wrong.

**Status of the defaults:** they are engineering starting points, not
field-tuned values. This repository has no recorded live-call session that
validates them, so treat the table as the tuning surface, not as recommended
settings. If endpointing misbehaves, note the timestamp from the log under
`logs/` and attach `aivoice support` output before changing numbers.

---

## 14. "another instance is already running"

Only one pipeline may hold a data root at a time. Two instances both publish
into `AI_Virtual_Mic` and write the same log, which sounds like garbled audio
rather than like a collision, so `aivoice run` and `aivoice inbound` take an
exclusive lock and the second one exits:

```
error: another aivoice pipeline is already running on <data root> (pid 12345)
```

Fix the cause, not the symptom:

* if a pipeline is genuinely running, use it (or stop it with Ctrl-C);
* if a previous run was killed hard, the lock is released by the OS when that
  process died - re-run and it will succeed;
* if you really need two pipelines, give each its own data root with
  `AIVOICE_ROOT=/path/to/other aivoice run`.

## 15. "config was written by a newer version" / upgrade after update

Configs carry a `schema_version`. On a downgrade or a mixed install you can see
one of:

```
error: config schema 3 is newer than this release supports (2); upgrade aivoice
```

That is deliberate: reading a newer config with an older release would silently
drop the settings it does not know about. Either update the package
(`bash scripts/install.sh`) or run the older release against a copy of the
config.

When you upgrade, migrate the existing file instead of editing it by hand:

```bash
aivoice upgrade --dry-run   # show what would be rewritten
aivoice upgrade             # rewrite in place, keeping comments, write <file>.bak
```

The migrated file is parsed and validated before it replaces the original, so a
failed migration leaves your config untouched.

## 16. Model downloads (historical: Gemma terms gate removed)

The default LLM is now Qwen 2.5 1.5B (Apache-2.0, ungated), so `aivoice
download` no longer refuses the `llm` group or writes `licenses/model-terms.json`.
If you still see a terms prompt, you are on a pre-migration build; upgrade the
package. Other groups (`stt`, `tts`, `vad`, `kokoro`) are also ungated. If you
do not want the LLM at all, `--profile fast_call` and `--mode passthrough`
run without it.

## 17. Cold first turn is slow (prefill)

The first rewrite of a session pays the full prefill cost (~2.0 s on 2 vCPU).
Subsequent turns reuse the KV cache when `llm.cache_prompt` is enabled (the
default) and drop to ~0.7-0.8 s. If every turn feels like the first:

- Confirm `llm.cache_prompt: true` in the effective config (`aivoice config`).
- Avoid `--profile accurate_rewrite` on the very first turn after a cold start;
  warm the engine with one `aivoice selftest` first.
- Do not set `AIVOICE__LLM__CACHE_PROMPT=false` unless debugging.

## 18. Silence, push-to-talk and clipped words

Push-to-talk boundaries are exact: Enter starts, Enter stops, and the utterance
is finalised the moment you release. If words are clipped at the start or end:

- Increase the lead-in: `--set vad.min_silence_ms=260` (default 250) or
  `--set vad.speech_pad_ms=...` if exposed by your build.
- Do not mix `--ptt` with VAD-driven endpointing in the same run; pick one.
- For automatic (non-PTT) mode, raise `vad.min_silence_ms` if the engine cuts
  you off mid-pause, or lower it if turns feel sluggish.
- VAD needs at least ~250 ms of audio; very short utterances may be dropped by
  the segmenter. Use `--ptt` for single-word replies.

## 19. Glossary masks (`[[T0]]`) leak or drop a fact

Masks are restored verbatim; if a mask survives into the spoken output, or a
price/name disappears:

- A mask in the output means the LLM did not restore it and the rewrite was
  rejected - the corrected transcript should have been spoken instead. Check the
  logs for `llm_rewrite_rejected`.
- If a fact silently disappears, the glossary variant is probably too fuzzy:
  tighten `protected_patterns` or add the exact spelling as a `canonical` term.
- `aivoice glossary suggest` mines saved transcripts for near-misses; review
  before adding anything automatically.
- Masks are positional: reordering the transcript mid-call can detach a mask
  from its fact. Keep edits to the glossary, not to live transcripts.

## 20. Clear errors when audio devices or model terms are missing

- No capture device / no PulseAudio: `aivoice doctor` lists the detected
  devices and the exact package to install; `aivoice setup --simulate` runs the
  whole flow against fakes so CI and containers never need hardware.
- Model terms (historical): the Gemma terms gate was removed with the Qwen
  migration; `aivoice download` fetches the LLM without a prompt.
- Missing virtual mic: `aivoice route on` (or `scripts/virtual_mic.sh on`) is
  idempotent; `aivoice route status` reports whether `AI_Clean_Microphone`
  exists. Re-run after a PulseAudio/PipeWire restart.
- Stale published wheel ignored: the installer caches a "no release" result for
  only 5 minutes now; pass `--refresh-wheel` (or `--no-compile`, which always
  re-probes) to pick up a wheel published moments ago.
