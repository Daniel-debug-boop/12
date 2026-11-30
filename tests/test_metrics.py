"""Metrics: percentiles, counters and the JSONL sink."""

from __future__ import annotations

import json

from aivoice.metrics import Metrics, Stopwatch


def test_percentiles():
    m = Metrics()
    for i in range(1, 101):
        m.record("x", float(i))
    st = m.stats("x")
    assert st.count == 100
    assert 50 <= st.p50_ms <= 51
    assert 94 <= st.p95_ms <= 96
    assert st.max_ms == 100
    assert st.min_ms == 1


def test_empty_stats():
    st = Metrics().stats("nope")
    assert st.count == 0 and st.p50_ms == 0


def test_counter():
    m = Metrics()
    m.counter("skipped")
    m.counter("skipped", 2)
    assert m.counters()["skipped"] == 3


def test_timer_records():
    m = Metrics()
    with m.timer("stage"):
        pass
    assert m.stats("stage").count == 1


def test_jsonl_sink(tmp_path):
    p = tmp_path / "m.jsonl"
    m = Metrics(p)
    m.record("stt_ms", 12.5, utt=1)
    rows = [json.loads(line) for line in p.read_text().splitlines()]
    assert rows[0]["stage"] == "stt_ms"
    assert rows[0]["ms"] == 12.5
    assert rows[0]["utt"] == 1


def test_stopwatch_laps():
    sw = Stopwatch()
    sw.lap("a")
    sw.lap("b")
    assert set(sw.laps) == {"a", "b"}
    assert sw.total_ms() >= 0


def test_table_contains_counters():
    m = Metrics()
    m.record("x", 1.0)
    m.counter("drops")
    table = m.table()
    assert "x" in table and "drops=1" in table


def test_percentiles_include_p99_for_tail_latency():
    m = Metrics()
    for i in range(1, 101):
        m.record("stage", float(i))
    st = m.stats("stage")
    assert st.p50_ms == 50.5
    assert st.p95_ms == 95.05
    assert st.p99_ms == 99.01
    assert "p99" in m.table()
