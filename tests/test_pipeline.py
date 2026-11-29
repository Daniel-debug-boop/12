from __future__ import annotations

from types import SimpleNamespace

from aivoice.config import Config
from aivoice.metrics import Metrics
from aivoice.pipeline import Pipeline, TextJob


def test_streaming_rewrite_is_buffered_and_falls_back_on_dropped_content():
    source = (
        "And so, my fellow Americans, ask not what your country can do for you, "
        "ask what you can do for your country."
    )
    rewrite = "Do not ask what your country can do for you, ask what you can do for your country."
    cfg = Config()
    cfg.llm.fast_skip.enabled = False
    cfg.runtime.print_transcript = False
    emitted = []

    class FakeGlossary:
        @staticmethod
        def protect(text):
            return SimpleNamespace(text=text, mapping={}, patterns=[])

    class FakeRewriter:
        @staticmethod
        def stream(*args, **kwargs):
            yield rewrite

    pipeline = Pipeline.__new__(Pipeline)
    pipeline.cfg = cfg
    pipeline.metrics = Metrics()
    pipeline.glossary = FakeGlossary()
    pipeline.rewriter = FakeRewriter()
    pipeline._is_stale = lambda generation: False
    pipeline._emit = lambda job, text, source: emitted.append((text, source))

    pipeline._process_text(TextJob(1, source, 0, 0.0))

    assert emitted
    assert all(kind == "fallback" for _, kind in emitted)
    assert " ".join(text for text, _ in emitted) == source
    assert pipeline.metrics.counters()["llm_rewrite_rejected"] == 1
