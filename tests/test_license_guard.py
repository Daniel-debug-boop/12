import json
from pathlib import Path

import pytest

from aivoice import license_guard as lg


def test_hardware_id_is_stable_string():
    hid = lg.hardware_id()
    assert isinstance(hid, str) and len(hid) > 0


def test_trial_starts_and_counts_down(tmp_path: Path):
    ok, remaining = lg.trial_status(root=tmp_path)
    assert ok is True
    assert remaining > 0


def test_activate_rejects_bad_key(tmp_path: Path):
    ok, msg = lg.activate("not-a-valid-key", root=tmp_path)
    assert ok is False
    assert msg


def test_activate_accepts_generated_key(tmp_path: Path):
    good = lg.generate_key(lg.hardware_id(), expires=int(lg._now() + 3600))
    ok, msg = lg.activate(good, root=tmp_path)
    assert ok is True
    assert lg.is_licensed(root=tmp_path)


def test_expired_license_rejected(tmp_path: Path):
    hid = lg.hardware_id()
    expired = lg.generate_key(hid, expires=int(lg._now() - 10))
    ok, msg = lg.activate(expired, root=tmp_path)
    assert ok is False
    assert "expired" in msg


def test_check_access_shape(tmp_path: Path):
    ok, reason = lg.check_access(root=tmp_path)
    assert isinstance(ok, bool)
    assert isinstance(reason, str)
