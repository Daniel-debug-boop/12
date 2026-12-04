"""The cloud relay contract over loopback: no Azure/Google account needed."""

from __future__ import annotations

import numpy as np
import pytest

from aivoice.cloud import (
    CloudClient,
    CloudError,
    CloudReply,
    CloudServer,
    decode_audio,
    encode_audio,
)


def _handler(pcm: np.ndarray, sample_rate: int, language: str) -> CloudReply:
    # Reverse the audio so the client can tell the reply from the input.
    out = np.ascontiguousarray(pcm[::-1])
    return CloudReply(
        text=f"heard {pcm.size} samples in {language}",
        audio=out,
        sample_rate=sample_rate,
        reason="loopback",
        timings={"stt_ms": 1.0},
    )


def _pair(token: str | None = "secret") -> tuple[CloudServer, CloudClient]:
    server = CloudServer(_handler, port=0, token=token).start()
    client = CloudClient(server.url, token=token, timeout=10.0)
    return server, client


def test_a_turn_round_trips_audio_and_text() -> None:
    server, client = _pair()
    try:
        audio = (np.sin(np.arange(3200) / 7.0) * 0.2).astype(np.float32)
        reply = client.turn(audio, 16000, language="en")
        assert reply.text == "heard 3200 samples in en"
        assert reply.reason == "loopback"
        assert reply.sample_rate == 16000
        assert reply.audio.size == audio.size
        assert np.allclose(reply.audio, audio[::-1], atol=1e-3)
        assert reply.timings["cloud_ms"] >= 0
        assert client.health() is True
    finally:
        server.close()


def test_a_missing_or_wrong_token_is_refused() -> None:
    server, _client = _pair()
    try:
        audio = np.zeros(160, dtype=np.float32)
        with pytest.raises(CloudError) as err:
            CloudClient(server.url, token="wrong", timeout=10.0).turn(audio, 16000)
        assert "401" in str(err.value)
        with pytest.raises(CloudError) as err:
            CloudClient(server.url, token=None, timeout=10.0).turn(audio, 16000)
        assert "401" in str(err.value)
    finally:
        server.close()


def test_a_public_bind_without_a_token_is_refused() -> None:
    with pytest.raises(CloudError) as err:
        CloudServer(_handler, host="0.0.0.0", port=0, token=None)
    assert "token" in str(err.value)


def test_pcm16_round_trip_and_bounds() -> None:
    audio = np.array([-1.0, -0.5, 0.0, 0.5, 1.0], dtype=np.float32)
    payload = encode_audio(audio, 16000)
    back, rate = decode_audio(payload)
    assert rate == 16000
    assert np.allclose(back, audio, atol=1e-4)
    with pytest.raises(CloudError):
        encode_audio(np.zeros(16000 * 61, dtype=np.float32), 16000)
    with pytest.raises(CloudError):
        decode_audio({"pcm16": "not base64", "sample_rate": 16000})
    with pytest.raises(CloudError):
        decode_audio({"pcm16": "", "sample_rate": 44100 * 10})


def _stage_pair() -> tuple[CloudServer, CloudClient]:
    def stt(pcm: np.ndarray, sample_rate: int, language: str):
        from aivoice.cloud import SttReply

        return SttReply(text="hello", language=language or "en", confidence=0.9)

    def llm(text: str, mode: str, language: str):
        from aivoice.cloud import LlmReply

        return LlmReply(text=f"{text} (fixed)", reason=mode)

    def tts(text: str, voice: str):
        from aivoice.cloud import TtsReply

        return TtsReply(
            audio=np.zeros(1600, dtype=np.float32), sample_rate=16000, backend="fake"
        )

    server = CloudServer(
        _handler,
        port=0,
        token="secret",
        stt_handler=stt,
        llm_handler=llm,
        tts_handler=tts,
        capabilities={"stt": "fake", "llm": True, "tts_backend": "fake"},
    ).start()
    return server, CloudClient(server.url, token="secret", timeout=10.0)


def test_stage_routes_and_capabilities() -> None:
    server, client = _stage_pair()
    try:
        heard = client.stt(np.zeros(1600, dtype=np.float32), 16000)
        assert heard.text == "hello"
        assert heard.confidence == 0.9
        fixed = client.llm("helo", mode="rewrite")
        assert fixed.text == "helo (fixed)"
        spoken = client.tts("hi")
        assert spoken.backend == "fake"
        assert spoken.audio.size == 1600
        caps = client.capabilities()
        assert caps["capabilities"]["tts_backend"] == "fake"
    finally:
        server.close()


def test_a_disabled_stage_is_a_structured_error() -> None:
    server = CloudServer(_handler, port=0, token="secret").start()
    try:
        client = CloudClient(server.url, token="secret", timeout=10.0)
        with pytest.raises(CloudError) as err:
            client.tts("hi")
        assert "422" in str(err.value)
        assert "not enabled" in str(err.value)
    finally:
        server.close()


def test_transient_5xx_is_retried_with_a_bound() -> None:
    calls = {"n": 0}

    def flaky(text: str, mode: str, language: str):
        from aivoice.cloud import LlmReply

        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("temporary")
        return LlmReply(text="ok")

    server = CloudServer(_handler, port=0, token="secret", llm_handler=flaky).start()
    try:
        client = CloudClient(server.url, token="secret", timeout=10.0, retries=1)
        assert client.llm("x").text == "ok"
        assert calls["n"] == 2
    finally:
        server.close()


def test_reference_voice_validation(tmp_path) -> None:
    from aivoice.audio.io import write_wav
    from aivoice.cloud import validate_reference_voice

    short = tmp_path / "short.wav"
    write_wav(short, np.zeros(800, dtype=np.float32), 16000)
    with pytest.raises(CloudError):
        validate_reference_voice(short)
    good = tmp_path / "good.wav"
    write_wav(good, np.zeros(16000, dtype=np.float32), 16000)
    info = validate_reference_voice(good)
    assert info["seconds"] == 1.0 and info["sample_rate"] == 16000


def test_pipeline_builds_a_stage_route_from_config() -> None:
    from aivoice.config import Config
    from aivoice.pipeline import Pipeline

    cfg = Config()
    cfg.cloud.url = "http://127.0.0.1:9"
    cfg.cloud.timeout_s = 1.0
    cfg.llm.enabled = False
    pipe = Pipeline(cfg)
    assert pipe.cloud is None
    assert pipe.cloud_stages is not None
    assert pipe.cloud_stages.url == "http://127.0.0.1:9"
    assert pipe.cloud_stages.retries == 1


def test_hardware_adaptive_cloud_routes() -> None:
    from aivoice.config import CloudConfig

    local = CloudConfig()
    assert local.route("stt", "entry_cpu") is False
    assert local.route("llm", "entry_cpu") is False

    cloud = CloudConfig(url="https://voice.example.com")
    assert cloud.route("stt", "entry_cpu") is True
    assert cloud.route("stt", "mid_tier") is False
    assert cloud.route("stt", "gpu_ultra") is False
    assert cloud.route("llm", "mid_tier") is True
    assert cloud.route("tts", "entry_cpu") is True

    forced = CloudConfig(url="https://voice.example.com", stt=True, llm=False)
    assert forced.route("stt", "gpu_ultra") is True
    assert forced.route("llm", "gpu_ultra") is False


def test_chatterbox_uses_the_reference_prompt(tmp_path) -> None:
    from aivoice.audio.io import write_wav
    from aivoice.config import TtsConfig
    from aivoice.errors import StageError
    from aivoice.stages.tts import Synthesizer

    ref = tmp_path / "voice.wav"
    write_wav(ref, np.zeros(1600, dtype=np.float32), 16000)

    calls = {}

    class Fake:
        sr = 16000

        def generate(self, text, **kwargs):
            calls.update(kwargs)
            return np.zeros(80, dtype=np.float32)

    synth = Synthesizer.__new__(Synthesizer)
    synth.cfg = TtsConfig(voice_ref=str(ref), backend="chatterbox")
    synth._chatterbox = Fake()
    synth._lock = __import__("threading").Lock()
    synth._sr = 16000
    synth._chatterbox_generate("hello")
    assert calls["audio_prompt_path"] == str(ref)

    def reject(self, text, **kwargs):
        raise TypeError("unexpected keyword")

    synth._chatterbox.generate = reject.__get__(synth._chatterbox, type(synth._chatterbox))
    with pytest.raises(StageError):
        synth._chatterbox_generate("hello")


def test_relay_refuses_unknown_reference_voices(tmp_path) -> None:
    from types import SimpleNamespace

    from aivoice.audio.io import write_wav
    from aivoice.cloud import pipeline_handlers

    ref = tmp_path / "voice.wav"
    write_wav(ref, np.zeros(16000, dtype=np.float32), 16000)

    class FakeSynth:
        backend = "chatterbox"

        def synthesize(self, text, *, profile):
            return np.zeros(160, dtype=np.float32), 16000

    pipe = SimpleNamespace(
        cfg=SimpleNamespace(
            resolve=lambda p: tmp_path / p if not str(p).startswith("/") else p,
            tts=SimpleNamespace(voice_ref=str(ref)),
            runtime=SimpleNamespace(profile="balanced"),
            llm=SimpleNamespace(enabled=True),
        ),
        synthesizer=FakeSynth(),
        rewriter=None,
        transcriber=None,
    )
    handlers = pipeline_handlers(pipe, reference_voice=ref)
    assert handlers["capabilities"]["reference_voice_conditioning"] is True
    reply = handlers["tts"]("hi", ref.name)
    assert reply.audio.size == 160
    with pytest.raises(CloudError):
        handlers["tts"]("hi", "someone-else.wav")
