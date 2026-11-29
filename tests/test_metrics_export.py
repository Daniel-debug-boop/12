"""Prometheus export: render format and the loopback endpoint."""

from __future__ import annotations

import urllib.error
import urllib.request

import pytest

from aivoice.metrics import Metrics
from aivoice.metrics_export import MetricsServer, parse_address, render


def _metrics() -> Metrics:
    m = Metrics()
    for value in (10.0, 20.0, 30.0):
        m.record("stt_ms", value)
    m.counter("llm_skipped", 2)
    return m


def test_render_emits_quantiles_and_counters():
    text = render(_metrics())
    assert 'aivoice_stage_duration_ms{stage="stt_ms",quantile="0.5"}' in text
    assert 'aivoice_stage_duration_ms{stage="stt_ms",quantile="0.95"}' in text
    assert 'aivoice_stage_samples_total{stage="stt_ms"} 3' in text
    assert 'aivoice_events_total{event="llm_skipped"} 2' in text
    assert text.endswith("\n")


def test_render_is_valid_with_no_samples():
    text = render(Metrics())
    assert "aivoice_stage_duration_ms" in text and text.endswith("\n")


def test_labels_are_escaped():
    m = Metrics()
    m.record('weird"name', 1.0)
    assert 'weird\\"name' in render(m)


def test_parse_address_defaults_to_loopback():
    assert parse_address(":9100") == ("127.0.0.1", 9100)
    assert parse_address("127.0.0.1:9100") == ("127.0.0.1", 9100)
    with pytest.raises(ValueError):
        parse_address("nonsense")
    with pytest.raises(ValueError):
        parse_address("127.0.0.1:99999")


def test_server_serves_metrics_and_404s_unknown_paths():
    server = MetricsServer(_metrics(), "127.0.0.1:0").start()
    try:
        base = f"http://127.0.0.1:{server.port}"
        with urllib.request.urlopen(f"{base}/metrics", timeout=5) as resp:
            body = resp.read().decode("utf-8")
            assert resp.status == 200
            assert "text/plain" in resp.headers["Content-Type"]
        assert 'stage="stt_ms"' in body
        with pytest.raises(urllib.error.HTTPError) as excinfo:
            urllib.request.urlopen(f"{base}/secrets", timeout=5)
        assert excinfo.value.code == 404
    finally:
        server.stop()


def test_stop_is_idempotent():
    server = MetricsServer(Metrics(), "127.0.0.1:0").start()
    server.stop()
    server.stop()
