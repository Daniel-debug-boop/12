from __future__ import annotations

import json
from pathlib import Path

import pytest

from aivoice import cli, consent
from aivoice.config import Config, TtsConfig
from aivoice.consent import ConsentRequiredError
from aivoice.stages.tts import Synthesizer

REFERENCE = b"RIFF....WAVEfmt fake-reference-bytes"


def _ref(tmp_path: Path, payload: bytes = REFERENCE, name: str = "ref.wav") -> Path:
    path = tmp_path / name
    path.write_bytes(payload)
    return path


def _cloning_cfg(ref: Path, backend_program: str = "openvoice-runner") -> TtsConfig:
    return TtsConfig(
        backend="command",
        command=["true"],
        expressive_worker_command=[backend_program, "--ref", "{ref}", "--out", "{out}"],
        voice_ref=str(ref),
    )


def test_backend_label_is_stable() -> None:
    cfg = _cloning_cfg(Path("/tmp/ref.wav"))
    assert consent.cloning_backend(cfg) == "expressive-worker:openvoice-runner"


def test_no_cloning_backend_means_no_consent_needed() -> None:
    assert consent.cloning_backend(TtsConfig()) is None
    assert consent.require_consent(TtsConfig()) == ""


def test_cloning_refused_before_acknowledgment(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(consent, "PROJECT_ROOT", tmp_path)
    ref = _ref(tmp_path)
    synth = Synthesizer(_cloning_cfg(ref))

    with pytest.raises(ConsentRequiredError) as exc:
        synth.load()
    assert "no consent is recorded" in str(exc.value)
    assert "aivoice consent grant" in str(exc.value.hint or "")


def test_cloning_allowed_after_grant_and_emits_disclosure(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    monkeypatch.setattr(consent, "PROJECT_ROOT", tmp_path)
    ref = _ref(tmp_path)
    cfg = _cloning_cfg(ref)
    label = consent.cloning_backend(cfg)

    record = consent.grant(ref, backend=label, root=tmp_path)
    assert record.reference_sha256 == consent.reference_digest(ref)
    assert record.ack_text_version == consent.ACK_TEXT_VERSION
    assert record.acknowledged_at.endswith("Z")

    Synthesizer(cfg).load()  # must not raise
    assert consent.DISCLOSURE in capsys.readouterr().err


def test_consent_is_bound_to_the_audio_bytes(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(consent, "PROJECT_ROOT", tmp_path)
    original = _ref(tmp_path, name="ref.wav")
    consent.grant(original, backend="expressive-worker:openvoice-runner", root=tmp_path)

    # Same path, different recording: consent must not carry over.
    swapped = _ref(tmp_path, payload=b"different speaker", name="ref.wav")
    assert not consent.is_consented(
        swapped, "expressive-worker:openvoice-runner", root=tmp_path
    )
    with pytest.raises(ConsentRequiredError):
        Synthesizer(_cloning_cfg(swapped)).load()


def test_consent_is_bound_to_the_model_identity(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(consent, "PROJECT_ROOT", tmp_path)
    ref = _ref(tmp_path)
    consent.grant(ref, backend="expressive-worker:old-model", root=tmp_path)
    with pytest.raises(ConsentRequiredError):
        Synthesizer(_cloning_cfg(ref, backend_program="new-model")).load()


def test_revoke_blocks_cloning_again(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(consent, "PROJECT_ROOT", tmp_path)
    ref = _ref(tmp_path)
    record = consent.grant(ref, backend="expressive-worker:openvoice-runner", root=tmp_path)

    assert consent.revoke(record.id, root=tmp_path) == 1
    assert consent.load_records(tmp_path) == []
    with pytest.raises(ConsentRequiredError):
        Synthesizer(_cloning_cfg(ref)).load()


def test_missing_reference_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ConsentRequiredError):
        consent.grant(tmp_path / "nope.wav", backend="x", root=tmp_path)


def test_unreadable_ledger_fails_closed(tmp_path: Path) -> None:
    path = consent.ledger_path(tmp_path)
    path.parent.mkdir(parents=True)
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ConsentRequiredError):
        consent.load_records(tmp_path)


def test_config_edit_cannot_create_consent(tmp_path: Path, monkeypatch) -> None:
    """Writing tts.* in YAML is not enough: the ledger is the only source."""
    monkeypatch.setattr(consent, "PROJECT_ROOT", tmp_path)
    ref = _ref(tmp_path)
    cfg = Config()
    cfg.tts.expressive_worker_command = ["openvoice-runner"]
    cfg.tts.voice_ref = str(ref)
    txt = tmp_path / "config" / "default.yaml"
    txt.parent.mkdir(parents=True)
    txt.write_text("tts:\n  voice_ref: " + str(ref) + "\n", encoding="utf-8")

    with pytest.raises(ConsentRequiredError):
        Synthesizer(cfg.tts).load()


# --------------------------------------------------------------------------- #
# CLI surface
# --------------------------------------------------------------------------- #
def test_cli_grant_show_revoke(tmp_path: Path, capsys) -> None:
    ref = _ref(tmp_path)
    root = tmp_path / "data"

    assert cli.main(
        [
            "consent",
            "grant",
            "--reference",
            str(ref),
            "--backend",
            "expressive-worker:openvoice-runner",
            "--yes",
            "--root",
            str(root),
        ]
    ) == 0
    out = capsys.readouterr().out
    assert "recorded consent" in out
    assert consent.DISCLOSURE in out

    assert cli.main(["consent", "list", "--root", str(root)]) == 0
    listed = capsys.readouterr().out
    assert "expressive-worker:openvoice-runner" in listed

    assert cli.main(["consent", "show", "--root", str(root)]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ack_text_version"] == consent.ACK_TEXT_VERSION
    assert len(payload["records"]) == 1

    record_id = payload["records"][0]["id"]
    assert cli.main(["consent", "revoke", record_id, "--root", str(root)]) == 0
    assert capsys.readouterr().out.strip().endswith("1 consent record(s)")

    assert cli.main(["consent", "list", "--root", str(root)]) == 0
    assert "no consent records" in capsys.readouterr().out


def test_cli_grant_needs_yes_when_not_interactive(tmp_path: Path, capsys) -> None:
    ref = _ref(tmp_path)
    code = cli.main(
        [
            "consent",
            "grant",
            "--reference",
            str(ref),
            "--backend",
            "b",
            "--root",
            str(tmp_path / "data"),
        ]
    )
    assert code == 2
    assert "without --yes" in capsys.readouterr().err
    assert consent.load_records(tmp_path / "data") == []


def test_cli_revoke_unknown_is_failure(tmp_path: Path, capsys) -> None:
    assert cli.main(["consent", "revoke", "deadbeef", "--root", str(tmp_path)]) == 1
    assert "revoked 0" in capsys.readouterr().out
