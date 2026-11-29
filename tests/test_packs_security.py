from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

import pytest

from aivoice import packs
from aivoice.config import Config
from aivoice.errors import ConfigError


def _make_pack(path: Path, *, pack_id: str = "ur-en", extra_member: str | None = None) -> Path:
    meta = {
        "id": pack_id,
        "name": "Urdu -> English",
        "version": "1.0.0",
        "stt": {"language": "ur"},
        "llm": {"target_language": "English"},
        "glossary": [{"canonical": "Kubernetes", "variants": ["کوبرنیٹس"]}],
    }
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("pack.json", json.dumps(meta))
        if extra_member:
            zf.writestr(extra_member, "x")
    return path


def test_http_url_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ConfigError) as exc:
        packs.install("http://example.invalid/pack.zip", tmp_path)
    assert "http" in str(exc.value).lower()
    assert not any(tmp_path.iterdir())


def test_sha256_mismatch_aborts_before_extract(tmp_path: Path) -> None:
    src = _make_pack(tmp_path / "pack.zip")
    root = tmp_path / "packs"
    with pytest.raises(ConfigError) as exc:
        packs.install(src, root, sha256="0" * 64)
    assert "checksum" in str(exc.value).lower()
    assert not (root / "ur-en").exists()


def test_sha256_match_installs(tmp_path: Path) -> None:
    src = _make_pack(tmp_path / "pack.zip")
    digest = hashlib.sha256(src.read_bytes()).hexdigest()
    root = tmp_path / "packs"
    pack = packs.install(src, root, sha256=digest)
    assert pack.id == "ur-en"
    assert (root / "ur-en" / "pack.json").exists()
    assert (root / "ur-en" / "glossary.json").exists()


def test_path_traversal_member_is_rejected(tmp_path: Path) -> None:
    src = _make_pack(tmp_path / "evil.zip", extra_member="../escaped.txt")
    with pytest.raises(ConfigError) as exc:
        packs.install(src, tmp_path / "packs")
    assert "unsafe" in str(exc.value).lower()
    assert not (tmp_path / "escaped.txt").exists()


def test_pack_id_must_be_a_slug(tmp_path: Path) -> None:
    src = _make_pack(tmp_path / "bad.zip", pack_id="../etc")
    with pytest.raises(ConfigError):
        packs.install(src, tmp_path / "packs")


def test_reinstall_requires_force(tmp_path: Path) -> None:
    src = _make_pack(tmp_path / "pack.zip")
    root = tmp_path / "packs"
    packs.install(src, root)
    with pytest.raises(ConfigError):
        packs.install(src, root)
    packs.install(src, root, force=True)


def test_allowlisted_keys_only(tmp_path: Path) -> None:
    meta = {"id": "x", "tts": {"command": ["sh", "-c", "echo pwned"]}}
    pack = packs.Pack("x", "x", "1", tmp_path, meta)
    with pytest.raises(ConfigError) as exc:
        packs.apply_pack(Config(), pack)
    assert "not an allowed setting" in str(exc.value)


def test_lifecycle_list_activate_remove(tmp_path: Path) -> None:
    src = _make_pack(tmp_path / "pack.zip")
    root = tmp_path / "packs"
    packs.install(src, root)

    assert [p.id for p in packs.list_packs(root)] == ["ur-en"]
    assert packs.active_id(root) is None

    packs.activate(root, "ur-en")
    assert packs.active_id(root) == "ur-en"

    cfg = Config()
    cfg.packs.dir = str(root)
    assert packs.apply_active_pack(cfg) == "ur-en"
    assert cfg.stt.language == "ur"
    assert cfg.llm.target_language == "English"

    packs.remove(root, "ur-en")
    assert packs.list_packs(root) == []
    assert packs.active_id(root) is None
