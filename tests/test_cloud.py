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
    server, _client = _pair()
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
