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


def test_download_includes_both_english_and_multilingual_base():
    from aivoice import download as dl

    artifacts = dl.ARTIFACTS
    stt = [a for a in artifacts if a.group == "stt"]
    paths = {a.dest for a in stt}
    assert "faster-whisper-base.en/model.bin" in paths
    assert "faster-whisper-base/model.bin" in paths


def test_resolve_model_uses_multilingual_when_installed(tmp_path, monkeypatch):
    root = tmp_path / "proj"
    (root / "models" / "faster-whisper-base").mkdir(parents=True)
    (root / "models" / "faster-whisper-base" / "model.bin").write_bytes(b"x")
    monkeypatch.chdir(root)
    import aivoice.stages.stt as stt_mod
    monkeypatch.setattr(stt_mod, "PROJECT_ROOT", root)
    from aivoice.config import SttConfig
    from aivoice.stages.stt import Transcriber

    tr = Transcriber(SttConfig(model="models/faster-whisper-base.en", language=None))
    assert tr._resolve_model() == str(root / "models" / "faster-whisper-base")


def test_resolve_model_english_explicit_keeps_base_en(tmp_path, monkeypatch):
    root = tmp_path / "proj"
    (root / "models" / "faster-whisper-base.en").mkdir(parents=True)
    (root / "models" / "faster-whisper-base.en" / "model.bin").write_bytes(b"x")
    monkeypatch.chdir(root)
    import aivoice.stages.stt as stt_mod
    monkeypatch.setattr(stt_mod, "PROJECT_ROOT", root)
    from aivoice.config import SttConfig
    from aivoice.stages.stt import Transcriber

    tr = Transcriber(SttConfig(model="models/faster-whisper-base.en", language="en"))
    assert tr._resolve_model() == str(root / "models" / "faster-whisper-base.en")


def test_resolve_model_non_english_warns_when_multilingual_missing(tmp_path, monkeypatch, caplog):
    import logging
    root = tmp_path / "proj"
    (root / "models" / "faster-whisper-base.en").mkdir(parents=True)
    (root / "models" / "faster-whisper-base.en" / "model.bin").write_bytes(b"x")
    monkeypatch.chdir(root)
    import aivoice.stages.stt as stt_mod
    monkeypatch.setattr(stt_mod, "PROJECT_ROOT", root)
    from aivoice.config import SttConfig
    from aivoice.stages.stt import Transcriber

    tr = Transcriber(SttConfig(model="models/faster-whisper-base.en", language="es"))
    with caplog.at_level(logging.WARNING):
        result = tr._resolve_model()
    assert "multilingual model" in caplog.text
    assert "aivoice download" in caplog.text
    assert result == str(root / "models" / "faster-whisper-base.en")
