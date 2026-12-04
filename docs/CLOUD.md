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
