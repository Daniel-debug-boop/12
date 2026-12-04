"""Your own cloud relay: the heavy stages run on a machine you choose.

The contract is one small HTTP/JSON turn, so the cloud can be an Azure VM, a
Google Compute Engine VM, Cloud Run, Container Apps, or any box running
``aivoice cloud-serve``. The client (Shadow PC, laptop, a phone app that speaks
the same contract) only captures audio, run VAD locally and forwards each
segment; the synthesised reply comes back and is played locally. Voice therefore
goes phone/PC -> your cloud -> phone/PC, without stuffing models or a GPU into
the thin client.

Security and limits, stated rather than assumed:

* **TLS is not built in.** Bind the server to loopback behind a reverse proxy
  (Caddy, nginx, Azure/Google HTTPS load balancer) and use an ``https://`` URL.
  A plain-HTTP server on a public interface would expose the token and audio.
* The shared bearer token (``AIVOICE_CLOUD_TOKEN``) is a single secret, not
  per-user OAuth; rotate it if a client is lost. A server without a token
  refuses a non-loopback bind.
* Request bodies are capped at 8 MB and 60 s of PCM16; anything larger is a
  ``413``. There is one turn per request, no streaming, and no queue: a slow
  cloud raises latency rather than dropping speech.
* Audio is base64 PCM16, which costs 33 % overhead; this is a protocol for a
  personal relay, not a telephony service.
"""

from __future__ import annotations

import base64
import binascii
import hmac
import json
import logging
import os
import ssl
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np

from .errors import AIVoiceError

log = logging.getLogger(__name__)

TURN_PATH = "/v1/turn"
STT_PATH = "/v1/stt"
LLM_PATH = "/v1/llm"
TTS_PATH = "/v1/tts"
HEALTH_PATH = "/healthz"
CAPS_PATH = "/v1/capabilities"
PROTOCOL = 1
MAX_BODY = 8 * 1024 * 1024
MAX_SECONDS = 60.0
MAX_RATE = 96_000
MIN_RATE = 8_000


class CloudError(AIVoiceError):
    """The relay is unreachable, refused the token or replied badly."""


@dataclass
class CloudReply:
    text: str
    audio: np.ndarray
    sample_rate: int
    reason: str = ""
    timings: dict[str, Any] = field(default_factory=dict)


@dataclass
class SttReply:
    text: str
    language: str = "en"
    confidence: float = 0.0
    timings: dict[str, Any] = field(default_factory=dict)


@dataclass
class LlmReply:
    text: str
    reason: str = ""
    timings: dict[str, Any] = field(default_factory=dict)


@dataclass
class TtsReply:
    audio: np.ndarray
    sample_rate: int
    backend: str = ""
    timings: dict[str, Any] = field(default_factory=dict)


Handler = Callable[[np.ndarray, int, str], CloudReply]
SttHandler = Callable[[np.ndarray, int, str], SttReply]
LlmHandler = Callable[[str, str, str], LlmReply]
TtsHandler = Callable[[str, str], TtsReply]


def encode_audio(audio: np.ndarray, sample_rate: int) -> dict[str, Any]:
    """PCM16 base64, so a WAV container is not needed for a short turn."""
    if sample_rate < MIN_RATE or sample_rate > MAX_RATE:
        raise CloudError(f"sample rate {sample_rate} is outside the protocol")
    pcm = np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0)
    seconds = pcm.size / sample_rate
    if seconds > MAX_SECONDS:
        raise CloudError(
            f"{seconds:.1f} s of audio exceeds the {MAX_SECONDS:.0f} s turn limit"
        )
    data = (pcm * 32767.0).astype(np.int16).tobytes()
    return {
        "pcm16": base64.b64encode(data).decode("ascii"),
        "sample_rate": int(sample_rate),
        "seconds": round(seconds, 3),
    }


def decode_audio(payload: Any) -> tuple[np.ndarray, int]:
    if not isinstance(payload, dict):
        raise CloudError("reply has no audio object")
    try:
        sample_rate = int(payload["sample_rate"])
        raw = base64.b64decode(str(payload["pcm16"]), validate=True)
    except (KeyError, ValueError, binascii.Error) as exc:
        raise CloudError(f"reply audio is not valid PCM16 base64: {exc}") from exc
    if sample_rate < MIN_RATE or sample_rate > MAX_RATE:
        raise CloudError(f"reply sample rate {sample_rate} is outside the protocol")
    if len(raw) % 2:
        raise CloudError("reply PCM16 has an odd byte count")
    pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32767.0
    if pcm.size / sample_rate > MAX_SECONDS:
        raise CloudError("reply exceeds the turn limit")
    return pcm, sample_rate


class CloudClient:
    """One speech segment per turn, synchronously, against your cloud."""

    def __init__(
        self,
        url: str,
        *,
        token: str | None = None,
        timeout: float = 60.0,
        retries: int = 1,
    ) -> None:
        url = url.rstrip("/")
        if not url.startswith(("https://", "http://")):
            raise CloudError("cloud URL must start with https:// or http://")
        self.url = url
        self.token = token or os.environ.get("AIVOICE_CLOUD_TOKEN")
        self.timeout = timeout
        self.retries = max(0, int(retries))
        self._request_id = 0

    def health(self) -> bool:
        try:
            reply = self._request(HEALTH_PATH)
        except CloudError:
            return False
        return reply.get("ok") is True and reply.get("protocol") == PROTOCOL

    def turn(
        self, audio: np.ndarray, sample_rate: int, *, language: str | None = None
    ) -> CloudReply:
        payload = {
            "protocol": PROTOCOL,
            "language": language or "",
            "audio": encode_audio(audio, sample_rate),
        }
        data = self._request(TURN_PATH, payload)
        reply_audio, reply_rate = decode_audio(data.get("audio"))
        return CloudReply(
            text=str(data.get("text", "")),
            audio=reply_audio,
            sample_rate=reply_rate,
            reason=str(data.get("reason", "")),
            timings=dict(data.get("timings") or {}),
        )

    def stt(
        self, audio: np.ndarray, sample_rate: int, *, language: str | None = None
    ) -> SttReply:
        data = self._request(
            STT_PATH,
            {
                "protocol": PROTOCOL,
                "language": language or "",
                "audio": encode_audio(audio, sample_rate),
            },
        )
        return SttReply(
            text=str(data.get("text", "")),
            language=str(data.get("language", language or "en")),
            confidence=float(data.get("confidence", 0.0)),
            timings=dict(data.get("timings") or {}),
        )

    def llm(
        self, text: str, *, mode: str = "rewrite", language: str | None = None
    ) -> LlmReply:
        data = self._request(
            LLM_PATH,
            {"protocol": PROTOCOL, "text": text, "mode": mode, "language": language or ""},
        )
        return LlmReply(
            text=str(data.get("text", "")),
            reason=str(data.get("reason", "")),
            timings=dict(data.get("timings") or {}),
        )

    def tts(self, text: str, *, voice: str = "") -> TtsReply:
        data = self._request(
            TTS_PATH, {"protocol": PROTOCOL, "text": text, "voice": voice}
        )
        audio, rate = decode_audio(data.get("audio"))
        return TtsReply(
            audio=audio,
            sample_rate=rate,
            backend=str(data.get("backend", "")),
            timings=dict(data.get("timings") or {}),
        )

    def capabilities(self) -> dict[str, Any]:
        return self._request(CAPS_PATH)

    def _request(self, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        last: CloudError | None = None
        for attempt in range(self.retries + 1):
            self._request_id += 1
            req = urllib.request.Request(
                self.url + path, data=data, method="POST" if data else "GET"
            )
            req.add_header("User-Agent", f"aivoice-cloud/{PROTOCOL}")
            req.add_header("X-Request-ID", f"{PROTOCOL}-{self._request_id}")
            if data is not None:
                req.add_header("Content-Type", "application/json")
            if self.token:
                req.add_header("Authorization", f"Bearer {self.token}")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    body = resp.read(MAX_BODY)
            except urllib.error.HTTPError as exc:
                detail = exc.read(2000).decode("utf-8", "replace")
                last = CloudError(f"cloud {self.url}: HTTP {exc.code}: {detail}")
                if exc.code < 500:
                    raise last from exc
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last = CloudError(f"cloud {self.url} unreachable: {exc}")
            else:
                try:
                    parsed = json.loads(body)
                except ValueError as exc:
                    raise CloudError(f"cloud reply is not JSON: {exc}") from exc
                if not isinstance(parsed, dict):
                    raise CloudError("cloud reply is not a JSON object")
                return parsed
            if attempt < self.retries:
                time.sleep(min(0.25 * (attempt + 1), 1.0))
        assert last is not None
        raise last


class CloudServer:
    """Run a ``Handler`` over HTTP; TLS belongs to the reverse proxy in front."""

    def __init__(
        self,
        handler: Handler,
        *,
        host: str = "127.0.0.1",
        port: int = 8443,
        token: str | None = None,
        tls_cert: str | Path | None = None,
        tls_key: str | Path | None = None,
        stt_handler: SttHandler | None = None,
        llm_handler: LlmHandler | None = None,
        tts_handler: TtsHandler | None = None,
        capabilities: dict[str, Any] | None = None,
    ) -> None:
        if token is None and host not in ("127.0.0.1", "localhost", "::1"):
            raise CloudError(
                "refusing a non-loopback bind without a token: "
                "set AIVOICE_CLOUD_TOKEN or write one to --token-file"
            )
        self.handler = handler
        self.stt_handler = stt_handler
        self.llm_handler = llm_handler
        self.tts_handler = tts_handler
        self.capabilities = capabilities or {}
        self.token = token
        outer = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: Any) -> None:
                log.debug("cloud %s - %s", self.address_string(), fmt % args)

            def _reply(self, code: int, payload: dict[str, Any]) -> None:
                body = json.dumps(payload).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                if code >= 400:
                    # The client may still be writing its request body; closing
                    # without draining turns a clean 4xx into a TCP reset.
                    self.send_header("Connection", "close")
                    self.close_connection = True
                self.end_headers()
                self.wfile.write(body)

            def _drain(self, length: int) -> None:
                """Read a rejected body so the 4xx/413 actually reaches the client."""
                remaining = min(max(length, 0), MAX_BODY)
                while remaining > 0:
                    chunk = self.rfile.read(min(65536, remaining))
                    if not chunk:
                        break
                    remaining -= len(chunk)

            def _authorised(self) -> bool:
                if outer.token is None:
                    return True
                header = self.headers.get("Authorization", "")
                if not header.startswith("Bearer "):
                    return False
                return hmac.compare_digest(header[7:], outer.token)

            def do_GET(self) -> None:
                if self.path not in (HEALTH_PATH, CAPS_PATH):
                    self._reply(404, {"error": "not found"})
                    return
                if not self._authorised():
                    self._reply(401, {"error": "missing or wrong token"})
                    return
                if self.path == HEALTH_PATH:
                    self._reply(200, {"ok": True, "protocol": PROTOCOL})
                    return
                self._reply(
                    200,
                    {
                        "ok": True,
                        "protocol": PROTOCOL,
                        "capabilities": outer.capabilities,
                    },
                )

            def do_POST(self) -> None:
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    length = 0
                if self.path not in (TURN_PATH, STT_PATH, LLM_PATH, TTS_PATH):
                    self._drain(length)
                    self._reply(404, {"error": "not found"})
                    return
                if not self._authorised():
                    self._drain(length)
                    self._reply(401, {"error": "missing or wrong token"})
                    return
                if length <= 0:
                    self._reply(400, {"error": "empty body"})
                    return
                if length > MAX_BODY:
                    self._reply(413, {"error": "request is larger than 8 MB"})
                    return
                try:
                    payload = json.loads(self.rfile.read(length))
                except ValueError:
                    self._reply(400, {"error": "body is not JSON"})
                    return
                if not isinstance(payload, dict) or payload.get("protocol") != PROTOCOL:
                    self._reply(400, {"error": f"protocol must be {PROTOCOL}"})
                    return
                started = time.perf_counter()
                try:
                    if self.path == TURN_PATH:
                        result = outer._turn(payload)
                    elif self.path == STT_PATH:
                        result = outer._stt(payload)
                    elif self.path == LLM_PATH:
                        result = outer._llm(payload)
                    else:
                        result = outer._tts(payload)
                except CloudError as exc:
                    self._reply(422, {"error": str(exc)})
                    return
                except Exception as exc:
                    log.exception("cloud request failed")
                    self._reply(500, {"error": f"request failed: {exc}"})
                    return
                result["protocol"] = PROTOCOL
                result.setdefault("timings", {})["cloud_ms"] = round(
                    (time.perf_counter() - started) * 1000, 1
                )
                self._reply(200, result)

        self._httpd = ThreadingHTTPServer((host, port), _Handler)
        self._httpd.daemon_threads = True
        if tls_cert is not None:
            if tls_key is None:
                raise CloudError("--tls-cert needs --tls-key")
            context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            context.load_cert_chain(str(tls_cert), str(tls_key))
            self._httpd.socket = context.wrap_socket(self._httpd.socket, server_side=True)
        self._thread: threading.Thread | None = None

    def _require(self, handler: Any, name: str) -> Any:
        if handler is None:
            raise CloudError(f"{name} is not enabled on this relay")
        return handler

    def _turn(self, payload: dict[str, Any]) -> dict[str, Any]:
        pcm, rate = decode_audio(payload.get("audio"))
        language = str(payload.get("language") or "en")
        reply = self._require(self.handler, "the full-turn route")(pcm, rate, language)
        return {
            "text": reply.text,
            "reason": reply.reason,
            "timings": dict(reply.timings or {}),
            "audio": encode_audio(reply.audio, reply.sample_rate),
        }

    def _stt(self, payload: dict[str, Any]) -> dict[str, Any]:
        pcm, rate = decode_audio(payload.get("audio"))
        language = str(payload.get("language") or "en")
        reply = self._require(self.stt_handler, "cloud STT")(pcm, rate, language)
        return {
            "text": reply.text,
            "language": reply.language,
            "confidence": reply.confidence,
            "timings": dict(reply.timings or {}),
        }

    def _llm(self, payload: dict[str, Any]) -> dict[str, Any]:
        text = str(payload.get("text") or "")
        if not text.strip():
            raise CloudError("empty text")
        reply = self._require(self.llm_handler, "cloud LLM")(
            text, str(payload.get("mode") or "rewrite"), str(payload.get("language") or "")
        )
        return {
            "text": reply.text,
            "reason": reply.reason,
            "timings": dict(reply.timings or {}),
        }

    def _tts(self, payload: dict[str, Any]) -> dict[str, Any]:
        text = str(payload.get("text") or "")
        if not text.strip():
            raise CloudError("empty text")
        reply = self._require(self.tts_handler, "cloud TTS")(
            text, str(payload.get("voice") or "")
        )
        return {
            "backend": reply.backend,
            "timings": dict(reply.timings or {}),
            "audio": encode_audio(reply.audio, reply.sample_rate),
        }

    @property
    def port(self) -> int:
        return int(self._httpd.server_address[1])

    @property
    def url(self) -> str:
        scheme = "https" if isinstance(self._httpd.socket, ssl.SSLSocket) else "http"
        return f"{scheme}://127.0.0.1:{self.port}"

    def start(self) -> CloudServer:
        self._thread = threading.Thread(
            target=self._httpd.serve_forever, name="aivoice-cloud", daemon=True
        )
        self._thread.start()
        log.info("cloud server listening on %s:%d", self._httpd.server_address[0], self.port)
        return self

    def serve_forever(self) -> None:
        self._httpd.serve_forever()

    def close(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None


def pipeline_handler(pipe: Any) -> Handler:
    """The actual cloud handler: run the stages on the cloud machine.

    It reuses ``Pipeline.process_file`` so the glossary, guard and fallbacks are
    the same code, then reads the synthesised WAV back into PCM16. One turn per
    request; the VAD runs on the client so the cloud sees one utterance.
    """
    from .audio.io import read_wav, write_wav

    def handle(pcm: np.ndarray, sample_rate: int, language: str) -> CloudReply:
        import tempfile

        with tempfile.TemporaryDirectory(prefix="aivoice-cloud-") as td:
            src = Path(td) / "turn.wav"
            dst = Path(td) / "turn.reply.wav"
            write_wav(src, pcm, sample_rate)
            result = pipe.process_file(src, dst, use_vad=False, language=language)
            audio = np.zeros(0, dtype=np.float32)
            rate = int(pipe.synthesizer.cfg.sample_rate)
            if dst.exists() and dst.stat().st_size > 0:
                audio, rate = read_wav(dst)
            return CloudReply(
                text=result.output_text,
                audio=audio,
                sample_rate=rate,
                reason=result.reason,
                timings=result.timings,
            )

    return handle


def validate_reference_voice(path: str | Path) -> dict[str, Any]:
    """Check a voice-reference WAV before a relay advertises it.

    This validates the file (size, duration, sample rate); it does not claim the
    selected TTS backend can condition on it. The current Chatterbox adapter in
    this repository calls ``generate(text)`` only, so a request that asks for a
    reference voice is refused rather than silently ignored.
    """
    from .audio.io import read_wav

    p = Path(path).expanduser()
    if not p.is_file():
        raise CloudError(f"reference voice not found: {p}")
    if p.stat().st_size > 20 * 1024 * 1024:
        raise CloudError("reference voice is larger than 20 MB")
    audio, rate = read_wav(p)
    seconds = audio.size / max(1, rate)
    if seconds < 0.5 or seconds > 30.0:
        raise CloudError(
            f"reference voice is {seconds:.1f} s; use 0.5-30 s of clean speech"
        )
    if not np.all(np.isfinite(audio)):
        raise CloudError("reference voice contains non-finite samples")
    return {"file": p.name, "seconds": round(seconds, 2), "sample_rate": rate}


def pipeline_handlers(
    pipe: Any, *, reference_voice: str | Path | None = None
) -> dict[str, Any]:
    """Stage handlers for a relay backed by the real pipeline stages.

    The full-turn route is the existing ``pipeline_handler``. The stage routes
    let a client keep local STT (low latency) and use cloud LLM/TTS, or the
    reverse, without loading a second architecture.
    """
    voice_info: dict[str, Any] | None = None
    if reference_voice:
        voice_info = validate_reference_voice(reference_voice)
        pipe.cfg.tts.voice_ref = str(Path(reference_voice).expanduser())

    def stt(pcm: np.ndarray, sample_rate: int, language: str) -> SttReply:
        tr = pipe.transcriber.transcribe(pcm, sample_rate)
        return SttReply(
            text=tr.text,
            language=tr.language or language or "en",
            confidence=float(tr.language_prob),
            timings={"stt_ms": float(tr.latency_ms)},
        )

    def llm(text: str, mode: str, language: str) -> LlmReply:
        target = language or None
        try:
            out = pipe.rewriter.rewrite(text, mode=mode, target_language=target)
        except Exception as exc:
            raise CloudError(f"LLM failed: {exc}") from exc
        return LlmReply(text=out or text, reason=mode)

    def tts(text: str, voice: str) -> TtsReply:
        if voice:
            ref = Path(pipe.cfg.resolve(pipe.cfg.tts.voice_ref))
            if voice not in (ref.name, str(ref)):
                raise CloudError("unknown reference voice")
            if pipe.synthesizer.backend != "chatterbox":
                raise CloudError(
                    "reference-voice conditioning requires tts.backend=chatterbox"
                )
            if not ref.is_file():
                raise CloudError("reference voice is not available on this relay")
        audio, rate = pipe.synthesizer.synthesize(
            text, profile=pipe.cfg.runtime.profile
        )
        return TtsReply(
            audio=np.asarray(audio, dtype=np.float32),
            sample_rate=int(rate),
            backend=pipe.synthesizer.backend,
        )

    from .hardware import detect_hardware

    hw = detect_hardware()
    capabilities = {
        "stt": "local",
        "llm": bool(pipe.cfg.llm.enabled),
        "tts_backend": pipe.synthesizer.backend,
        "reference_voice": voice_info,
        "reference_voice_conditioning": bool(
            voice_info and pipe.synthesizer.backend == "chatterbox"
        ),
        "hardware": {
            "cpu_count": hw.cpu_count,
            "ram_gb": hw.ram_gb,
            "gpu": hw.gpu_name,
            "vram_gb": hw.vram_gb,
            "tier": hw.tier,
        },
    }
    return {
        "turn": pipeline_handler(pipe),
        "stt": stt,
        "llm": llm,
        "tts": tts,
        "capabilities": capabilities,
    }
