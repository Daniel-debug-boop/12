"""Tamper-evident consent ledger: hash chain, tombstones and legacy files."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from aivoice import consent
from aivoice.consent import ConsentRequiredError


def _ref(tmp_path: Path, payload: bytes = b"reference-speaker-bytes") -> Path:
    path = tmp_path / "ref.wav"
    path.write_bytes(payload)
    return path


def _ledger(root: Path) -> dict:
    return json.loads(consent.ledger_path(root).read_text(encoding="utf-8"))


def test_grant_records_a_chain_head(tmp_path: Path):
    ref = _ref(tmp_path)
    record = consent.grant(ref, backend="expressive-worker:runner", root=tmp_path)
    ledger = _ledger(tmp_path)
    assert ledger["version"] == 2
    assert ledger["head_hash"] == record.entry_hash
    assert record.prev_hash == ""
    ok, detail = consent.verify_chain(consent.load_entries(tmp_path))
    assert ok, detail


def test_two_grants_link_to_each_other(tmp_path: Path):
    first = consent.grant(_ref(tmp_path), backend="a", root=tmp_path)
    second = consent.grant(_ref(tmp_path, b"other"), backend="b", root=tmp_path)
    entries = consent.load_entries(tmp_path)
    assert [e.id for e in entries] == [first.id, second.id]
    assert second.prev_hash == first.entry_hash
    assert consent.verify_chain(entries)[0]


def test_editing_a_record_is_detected(tmp_path: Path):
    consent.grant(_ref(tmp_path), backend="expressive-worker:runner", root=tmp_path)
    ledger = _ledger(tmp_path)
    ledger["records"][0]["backend"] = "expressive-worker:someone-else"
    consent.ledger_path(tmp_path).write_text(json.dumps(ledger), encoding="utf-8")

    with pytest.raises(ConsentRequiredError, match="integrity check"):
        consent.load_entries(tmp_path)
    with pytest.raises(ConsentRequiredError):
        consent.load_records(tmp_path)


def test_deleting_an_entry_from_the_middle_is_detected(tmp_path: Path):
    consent.grant(_ref(tmp_path, b"one"), backend="a", root=tmp_path)
    consent.grant(_ref(tmp_path, b"two"), backend="b", root=tmp_path)
    ledger = _ledger(tmp_path)
    del ledger["records"][0]
    consent.ledger_path(tmp_path).write_text(json.dumps(ledger), encoding="utf-8")

    with pytest.raises(ConsentRequiredError, match="integrity check"):
        consent.load_entries(tmp_path)


def test_revoke_appends_a_tombstone_instead_of_deleting(tmp_path: Path):
    record = consent.grant(_ref(tmp_path), backend="a", root=tmp_path)
    assert consent.revoke(record.id, root=tmp_path) == 1

    entries = consent.load_entries(tmp_path)
    assert len(entries) == 2
    assert entries[-1].action == "revoke" and entries[-1].target == record.id
    assert consent.load_records(tmp_path) == []  # active grants
    assert consent.verify_chain(entries)[0]


def test_regrant_supersedes_with_a_new_chain_entry(tmp_path: Path):
    ref = _ref(tmp_path)
    consent.grant(ref, backend="a", root=tmp_path)
    second = consent.grant(ref, backend="a", root=tmp_path)

    entries = consent.load_entries(tmp_path)
    assert [e.action for e in entries] == ["grant", "revoke", "grant"]
    active = consent.load_records(tmp_path)
    assert [e.id for e in active] == [second.id]
    assert active[0].acknowledged_at >= entries[0].acknowledged_at


def test_legacy_unchained_ledger_still_loads(tmp_path: Path):
    ref = _ref(tmp_path)
    payload = {
        "version": 1,
        "records": [
            {
                "id": consent.reference_digest(ref)[:16],
                "reference": str(ref.resolve()),
                "reference_sha256": consent.reference_digest(ref),
                "backend": "a",
                "ack_text_version": "1.0",
                "acknowledged_at": "2026-01-01T00:00:00Z",
                "note": "",
                "version": 1,
            }
        ],
    }
    path = consent.ledger_path(tmp_path)
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(payload), encoding="utf-8")

    assert len(consent.load_records(tmp_path)) == 1

    # The next write upgrades it to a chain without losing the grant.
    consent.grant(_ref(tmp_path, b"second"), backend="b", root=tmp_path)
    entries = consent.load_entries(tmp_path)
    assert len(entries) == 2
    assert consent.verify_chain(entries)[0]


def test_cli_verify_reports_ok_and_tampering(tmp_path: Path, capsys):
    from aivoice import cli

    consent.grant(_ref(tmp_path), backend="a", root=tmp_path)
    assert cli.main(["consent", "verify", "--root", str(tmp_path)]) == 0
    assert "consent ledger ok" in capsys.readouterr().out

    ledger = _ledger(tmp_path)
    ledger["records"][0]["note"] = "edited"
    consent.ledger_path(tmp_path).write_text(json.dumps(ledger), encoding="utf-8")
    # A broken chain fails closed before the command can report it.
    assert cli.main(["consent", "verify", "--root", str(tmp_path)]) == 1
    assert "integrity check" in capsys.readouterr().err
