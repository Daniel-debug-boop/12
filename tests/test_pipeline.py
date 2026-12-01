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


def test_rewrite_audio_starts_only_after_coverage_is_proven():
    """The gate releases mid-stream, and never before the proof exists."""
    source = (
        "so um basically we was going to the the shop yesterday and it cost "
        "too much money you know"
    )
    tokens = ["We", " were", " going", " to", " the", " shop", " yesterday,",
              " and", " it", " cost", " too", " much", " money."]
    cfg = Config()
    cfg.llm.fast_skip.enabled = False
    cfg.runtime.print_transcript = False
    emitted: list[tuple[str, str]] = []
    emitted_per_token: list[int] = []

    class FakeGlossary:
        @staticmethod
        def protect(text):
            return SimpleNamespace(text=text, mapping={}, patterns=[])

    class FakeRewriter:
        @staticmethod
        def stream(*args, **kwargs):
            for token in tokens:
                yield token
                # Control returns here only after the pipeline handled the token.
                emitted_per_token.append(len(emitted))

    pipeline = Pipeline.__new__(Pipeline)
    pipeline.cfg = cfg
    pipeline.metrics = Metrics()
    pipeline.glossary = FakeGlossary()
    pipeline.rewriter = FakeRewriter()
    pipeline._is_stale = lambda generation: False
    pipeline._emit = lambda job, text, source: emitted.append((text, source))

    pipeline._process_text(TextJob(1, source, 0, 0.0))

    assert emitted and all(kind == "llm" for _, kind in emitted)
    # Audio started while tokens were still arriving, not after the last one.
    assert any(count > 0 for count in emitted_per_token[:-1])
    assert pipeline.metrics.counters().get("llm_gate_released_early") == 1
    assert pipeline.metrics.counters().get("llm_rewrite_rejected", 0) == 0
