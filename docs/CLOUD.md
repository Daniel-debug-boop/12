# Your own cloud relay

The cloud is **your** machine, not a vendor: Azure, Google Compute Engine,
Cloud Run, Container Apps, a home server. `aivoice cloud-serve` runs the heavy
stages there (denoise, STT, guard, LLM, TTS); the thin client (Shadow PC,
laptop, a phone app speaking the same JSON) only captures audio, runs VAD
locally and plays the reply. Voice goes client → your cloud → client, so a
phone or a Shadow PC needs no GPU, no models and no 4 GB of weights.

This is not a hosted service: nothing here creates an Azure or Google account,
and it is not a native mobile app. The contract is HTTP/JSON and is meant to be
reached through *your* HTTPS front.

## Run it

On the cloud machine (models and the repo installed):

```bash
export AIVOICE_CLOUD_TOKEN="a long random secret"
aivoice cloud-serve --host 127.0.0.1 --port 8443 \
    --token-file "$HOME/.config/aivoice-cloud.token"
```

Keep it bound to loopback and put an HTTPS proxy in front, because TLS is the
proxy's job, not the relay's:

```caddyfile
voice.example.com {
    reverse_proxy 127.0.0.1:8443
}
```

* **Azure**: a small VM (or Container Apps) with Caddy/nginx and an HTTPS
  listener; open 443 only, keep 8443 on loopback. Model load took 12.6 s here,
  so a scale-to-zero service pays that on every cold start — keep one warm
  instance.
* **Google**: a Compute Engine VM with the same proxy, or Cloud Run with
  `--min-instances 1`, `--timeout 300`, and the token in a secret. Cloud Run
  gives HTTPS for free; the container runs the same command.
* **Any box**: the two commands above; the only requirement is Python 3.10–3.13
  and the models in `AIVOICE_ROOT`.

On the thin client:

```bash
export AIVOICE_CLOUD_TOKEN="the same secret"
aivoice run --profile fast_call --cloud https://voice.example.com
aivoice once in.wav -o out.wav --cloud https://voice.example.com
```

The client loads no STT/LLM/TTS models in cloud mode (only VAD and audio), so
`--cloud` is also the low-RAM path. A phone or a Shadow PC that is not a Linux
Python install needs an app or a small bridge that speaks the same contract:
`POST /v1/turn` with `{"protocol": 1, "language": "en", "audio":
{"pcm16": "<base64>", "sample_rate": 16000, "seconds": ...}}` and a reply with
`text`, `reason`, `timings` and the same audio object; `GET /healthz` returns
`{"ok": true, "protocol": 1}`.

## Security and limits

* HTTPS comes from the proxy. A plain-HTTP public interface exposes the token
  and the audio; `CloudServer` refuses a non-loopback bind **without** a token
  for the same reason.
* The token is one shared bearer secret (constant-time comparison), not OAuth
  or per-user accounts. Rotate it if a client is lost; there is no revocation
  list.
* One turn per request, synchronous, no streaming and no queue. A slow cloud
  raises latency, it does not keep a backlog.
* Bodies are capped at 8 MB and 60 s of PCM16; larger requests get a 413.
  Audio is base64 PCM16 (33 % overhead) to keep the protocol stdlib-only.
* File mode sends one request for the whole file (the cloud runs its own VAD);
  live mode segments on the client so the reply can start before the caller
  stops speaking. `--cloud` and `--mode passthrough` cannot be combined.

## Verified here (loopback, real models)

`cloud-serve` + `once --cloud` on the same machine, one real LibriSpeech clip
per request, no audio device needed (file mode):

| Clip | Client wall | `cloud_ms` | Reply WAV | Text |
|---|---|---|---|---|
| 1 | 4.45 s (cold VAD load) | 3930 ms | 5.24 s @ 22.05 kHz | recognised |
| 2 | 2.28 s | 1937 ms | 3.40 s @ 22.05 kHz | recognised |
| 3 | 3.28 s | 2738 ms | 3.28 s @ 22.05 kHz | recognised |

A missing token now returns `HTTP 401: {"error": "missing or wrong token"}`
(after draining the rejected body; before that fix a large request surfaced as
a TCP reset instead of the 401). `tests/test_cloud.py` covers the loopback
round trip, PCM16 limits, auth refusal, the public-bind refusal and health.

**Not verified:** an actual Azure/Google deployment, the TLS proxy, a phone
app, live `run --cloud` (no audio device in this container), throughput or
multi-user use, cross-region/network latency, and a Shadow PC's audio path.
Those need the real machines; the contract and the loopback numbers above are
what can be checked here.

## Hybrid routing: move stages, not the whole app

A full-turn relay (`aivoice run --cloud URL`) loads no local models. A relay
can also be used one stage at a time, which is the cloud-first default for a
thin client that still wants local VAD and low-latency capture:

```yaml
cloud:
  url: https://voice.example.com
  stt: false        # keep local STT (or true to move recognition up)
  llm: true         # no local LLM is loaded
  tts: true         # no local premium TTS is loaded
  fallback_local_tts: true   # Piper speaks if the cloud TTS fails
  timeout_s: 30
  retries: 1
```

Set `AIVOICE_CLOUD_URL` instead of writing YAML; the token stays in
`AIVOICE_CLOUD_TOKEN`. Leaving `stt/llm/tts` unset means **adaptive**: with a
URL configured, LLM and TTS go to the cloud on every tier, and STT goes to the
cloud only on `entry_cpu` hardware (4 GB-class, few cores) where the local model
would be the bottleneck. Set `stt: false` to keep recognition local on a small
machine, or `stt: true` to force it up.

With this configuration `prepare()`
loads the local STT and a local TTS backend only as the fallback; the LLM is
not loaded or downloaded at all. If `stt: true`, the transcriber is not loaded
unless a cloud request fails and the local model happens to be installed.

| Endpoint | Purpose |
|---|---|
| `POST /v1/turn` | whole utterance: STT + LLM + TTS |
| `POST /v1/stt` | audio in, transcript/language/confidence out |
| `POST /v1/llm` | text + mode (`rewrite`/`translate`) out |
| `POST /v1/tts` | text in, PCM16 audio out |
| `GET /v1/capabilities` | which stages are ready, TTS backend, hardware tier |
| `GET /healthz` | liveness |

Every request carries `X-Request-ID`; the client retries only transport errors
and 5xx, up to `cloud.retries`, then gives up. 4xx is never retried.

### Fallbacks

* Cloud LLM failure: local LLM if it was loaded, otherwise the transcript is
  spoken unchanged. A cloud rewrite that fails the existing content-retention
  check is also replaced by the transcript.
* Cloud TTS failure: the local backend (Piper in the low-end profile) speaks.
* Cloud STT failure: local STT if available; the turn is lost only if both are
  unavailable.
* Full-turn cloud failure: the utterance is dropped with a warning rather than
  playing a late reply, and the instant bypass still passes the raw microphone.

### Chatterbox on the relay

The repository already has a Chatterbox TTS adapter. Run it on the GPU box:

```bash
pip install chatterbox-tts          # on the RTX 3090 machine
aivoice cloud-serve --set tts.backend=chatterbox --token-file ...
```

The adapter calls `ChatterboxTTS.from_pretrained(device="cuda" if available)`
and `generate(text)`. That interface is **not streaming**: first audio waits for
the whole generated clip. It also takes no language argument in this adapter,
so this repository does not claim Urdu, Punjabi or other multilingual output
from Chatterbox; only the local STT/LLM languages that are actually tested are
claimed. The GPU path uses CUDA automatically; there is no CUDA device in this
development VM, so the Chatterbox path is implemented but **not run or
benchmarked here**.

Reference voices: `cloud-serve --reference-voice file.wav` validates the file
(size, 0.5–30 s, finite samples), sets `tts.voice_ref`, and advertises it in
`/v1/capabilities`. With `tts.backend=chatterbox`, the adapter passes
`audio_prompt_path=<validated wav>` to `generate()`, so the same speaker is
conditioned per request. An unknown `voice` name, or a non-Chatterbox backend,
is refused with a structured error. `reference_voice_conditioning` is `true`
only when the backend is Chatterbox and a voice passed validation. This
path is code-complete but untested without the `chatterbox-tts` package/CUDA;
an older Chatterbox without the `audio_prompt_path` keyword raises a clear
`StageError` instead of silently using the default voice.

### Measured stage routes (loopback, real models)

Relay backed by the real CPU pipeline (base.en STT, Qwen 1.5B LLM, Piper),
same machine, one client:

| Call | Latency | Result |
|---|---|---|
| STT, 6.6 s clip | 2123 ms / 2193 ms | correct transcript, confidence 1.00 |
| LLM rewrite, cold / cached | 752 ms / 1 ms | punctuation restored |
| TTS, 28 characters | 89 ms / 86 ms | 2.47 s @ 22.05 kHz, Piper |

These are loopback numbers on a 4 vCPU VM with no GPU; they are not Chatterbox
or RTX 3090 numbers, and the network path was localhost. GPU memory, first-audio
latency for Chatterbox, concurrent users and cloud-region latency remain
unmeasured.
