from __future__ import annotations

import pytest

from aivoice.config import LlmConfig, SttConfig
from aivoice.errors import ModelMissingError
from aivoice.stages.llm import Rewriter, _trim_runaway, clean_llm_text
from aivoice.stages.stt import Transcriber, clean_transcript


def test_clean_transcript_normalizes_whisper_artifacts() -> None:
    assert clean_transcript(" - hello   world ,again") == "hello world, again"
    assert clean_transcript('  "quoted"  ') == "quoted"
    assert clean_transcript("") == ""


def test_transcriber_prefers_an_existing_path(tmp_path) -> None:
    model = tmp_path / "model"
    model.mkdir()
    tr = Transcriber(SttConfig(model=str(model)))
    assert tr._resolve_model() == str(model)


def test_transcriber_accepts_a_known_whisper_name() -> None:
    tr = Transcriber(SttConfig(model="tiny"))
    assert tr._resolve_model() == "tiny"


def test_transcriber_reports_a_missing_model() -> None:
    tr = Transcriber(SttConfig(model="/nonexistent/path/to/model"))
    with pytest.raises(ModelMissingError) as exc:
        tr._resolve_model()
    assert "aivoice download" in str(exc.value.hint or "")


def test_clean_llm_text_strips_scaffolding() -> None:
    assert clean_llm_text("Rewritten: hello there.") == "hello there."
    assert clean_llm_text("**bold** `code`") == "bold code"
    assert clean_llm_text('"quoted"') == "quoted"
    assert clean_llm_text("") == ""


def test_trim_runaway_keeps_first_sentence() -> None:
    source = "short question"
    verbose = "This is the answer. Here is a much longer explanation " * 8
    assert _trim_runaway(verbose, source).endswith(".")
    assert len(_trim_runaway(verbose, source)) < len(verbose)
    assert _trim_runaway("fine", source) == "fine"
    assert _trim_runaway("", source) == ""


def test_rewriter_reports_a_missing_model_first() -> None:
    rw = Rewriter(LlmConfig(model_path="/nonexistent/llm.gguf"))
    with pytest.raises(ModelMissingError):
        rw.load()


def test_rewriter_model_path_is_absolute_for_relative_config() -> None:
    rw = Rewriter(LlmConfig(model_path="models/x.gguf"))
    assert rw.model_path.is_absolute()
