"""Tier filtering must hold with and without --only, and doctor must match it."""

from __future__ import annotations

import json

import pytest

from aivoice import download
from aivoice.config import Config
from aivoice.download import Artifact, required_groups, select_artifacts
from aivoice.hardware import HardwareInfo

TIERS = ("entry_cpu", "mid_tier", "gpu_ultra")
DEFAULT_GROUPS = ("stt", "vad", "llm", "tts", "kokoro")
PAYLOAD = b"aivoice-tier-fixture"


def _dests(*, only: str | None = None, tier: str) -> list[str]:
    return [a.dest for a in select_artifacts(only=only, tier=tier)]


def _hardware(tier: str) -> HardwareInfo:
    return HardwareInfo(
        cpu_count=8, ram_gb=16.0, gpu_name=None, vram_gb=0.0, tier=tier
    )


def _local_artifact(
    tmp_path, name: str, *, group: str = "llm", tiers: frozenset[str] | None = None
) -> Artifact:
    src = tmp_path / f"{name}.remote"
    src.write_bytes(PAYLOAD)
    return Artifact(
        group=group,
        name=name,
        url=src.as_uri(),
        dest=f"{name}.bin",
        size=len(PAYLOAD),
        tiers=tiers,
    )


def test_only_llm_selects_one_artifact_per_tier() -> None:
    expected = {
        "entry_cpu": "qwen2.5-0.5b-instruct-q4_k_m.gguf",
        "mid_tier": "qwen2.5-1.5b-instruct-q4_k_m.gguf",
        "gpu_ultra": "qwen2.5-3b-instruct-q4_k_m.gguf",
    }
    for tier, dest in expected.items():
        assert _dests(only="llm", tier=tier) == [dest]


def test_only_stt_excludes_gpu_only_weights_on_cpu_tiers() -> None:
    for tier in ("entry_cpu", "mid_tier"):
        dests = _dests(only="stt", tier=tier)
        assert dests
        assert not [d for d in dests if "large-v3-turbo" in d]
    assert [d for d in _dests(only="stt", tier="gpu_ultra") if "large-v3-turbo" in d]


def test_only_never_pulls_gpu_only_artifacts_on_a_cpu_default() -> None:
    for group in DEFAULT_GROUPS:
        for tier in ("entry_cpu", "mid_tier"):
            dests = _dests(only=group, tier=tier)
            assert dests, group
            for dest in dests:
                art = next(a for a in download.ARTIFACTS if a.dest == dest)
                assert art.tiers is None or tier in art.tiers


def test_tier_agnostic_extras_are_selectable_everywhere() -> None:
    for tier in TIERS:
        assert _dests(only="stt-extra", tier=tier)
        assert _dests(only="tts-extra", tier=tier)


def test_piper_config_footprint_matches_the_documented_sizes() -> None:
    groups = required_groups(Config())
    assert groups == {"stt", "vad", "llm", "tts"}
    sizes = {
        tier: sum(a.size for a in select_artifacts(groups=groups, tier=tier))
        for tier in TIERS
    }
    assert sizes == {
        "entry_cpu": 1_415_336_077,  # 1.4 GB
        "mid_tier": 2_041_256_781,  # 2.0 GB (1.9 GiB)
        "gpu_ultra": 4_650_534_796,  # 4.7 GB
    }


def test_a_kokoro_config_swaps_pipers_63_mb_for_kokoro() -> None:
    cfg = Config()
    cfg.tts.backend = "kokoro"
    groups = required_groups(cfg)

    size = sum(a.size for a in select_artifacts(groups=groups, tier="mid_tier"))

    assert size == 2_331_748_280  # 2.3 GB


def test_models_present_is_tier_and_config_aware(tmp_path, monkeypatch) -> None:
    models = tmp_path / "models"
    monkeypatch.setattr(download, "MODELS_DIR", models)
    shared = _local_artifact(tmp_path, "shared", group="stt")
    gpu_only = _local_artifact(
        tmp_path, "gpu", group="stt", tiers=frozenset({"gpu_ultra"})
    )
    monkeypatch.setattr(download, "ARTIFACTS", (shared, gpu_only))
    monkeypatch.setattr(download, "required_groups", lambda cfg: {"stt"})
    cfg = Config()

    assert download.models_present(cfg, tier="entry_cpu") is False
    dest = models / shared.dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(PAYLOAD)
    assert download.models_present(cfg, tier="entry_cpu") is True
    assert download.models_present(cfg, tier="gpu_ultra") is False


def test_unknown_group_selects_nothing() -> None:
    assert select_artifacts(only="bogus", tier="gpu_ultra") == ()


def test_download_all_applies_tier_filter_with_only(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(download, "MODELS_DIR", tmp_path / "models")
    artifacts = (
        _local_artifact(tmp_path, "shared"),
        _local_artifact(tmp_path, "cpu", tiers=frozenset({"entry_cpu"})),
        _local_artifact(tmp_path, "mid", tiers=frozenset({"mid_tier"})),
        _local_artifact(tmp_path, "gpu", tiers=frozenset({"gpu_ultra"})),
    )
    monkeypatch.setattr(download, "ARTIFACTS", artifacts)
    monkeypatch.setattr(
        "aivoice.hardware.detect_hardware", lambda: _hardware("entry_cpu")
    )

    assert set(download.download_all(only="llm")) == {"shared.bin", "cpu.bin"}


def test_download_all_honours_an_explicit_tier_override(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(download, "MODELS_DIR", tmp_path / "models")
    artifacts = (
        _local_artifact(tmp_path, "shared"),
        _local_artifact(tmp_path, "cpu", tiers=frozenset({"entry_cpu"})),
        _local_artifact(tmp_path, "mid", tiers=frozenset({"mid_tier"})),
        _local_artifact(tmp_path, "gpu", tiers=frozenset({"gpu_ultra"})),
    )
    monkeypatch.setattr(download, "ARTIFACTS", artifacts)
    monkeypatch.setattr(
        "aivoice.hardware.detect_hardware", lambda: _hardware("entry_cpu")
    )

    manifest = download.download_all(only="llm", tier="gpu_ultra")
    assert set(manifest) == {"shared.bin", "gpu.bin"}


@pytest.mark.parametrize("tier", TIERS)
def test_doctor_and_download_select_the_same_artifacts(monkeypatch, tier: str) -> None:
    monkeypatch.setattr(
        "aivoice.hardware.detect_hardware", lambda: _hardware(tier)
    )
    for group in DEFAULT_GROUPS:
        checked = [name for name, _ok, _msg in download.verify_models({group}, tier=tier)]
        assert checked == _dests(only=group, tier=tier)
    checked = [name for name, _ok, _msg in download.verify_models(tier=tier)]
    assert checked == _dests(tier=tier)


CONFIG_CASES = (
    "piper",
    "kokoro",
    "llm-off",
    "tts-off",
    "energy-vad",
    "passthrough",
)


def _config_case(name: str) -> Config:
    cfg = Config()
    if name == "kokoro":
        cfg.tts.backend = "kokoro"
    elif name == "llm-off":
        cfg.llm.enabled = False
    elif name == "tts-off":
        cfg.tts.enabled = False
    elif name == "energy-vad":
        cfg.vad.backend = "energy"
    elif name == "passthrough":
        cfg.runtime.mode = "passthrough"
    return cfg


@pytest.mark.parametrize("name", CONFIG_CASES)
@pytest.mark.parametrize("tier", TIERS)
def test_doctor_download_and_support_agree_for_every_config(
    name: str, tier: str, tmp_path, monkeypatch
) -> None:
    models = tmp_path / "models"
    monkeypatch.setattr(download, "MODELS_DIR", models)
    monkeypatch.setattr("aivoice.hardware.detect_hardware", lambda: _hardware(tier))
    cfg = _config_case(name)
    groups = required_groups(cfg)
    expected = [a.dest for a in select_artifacts(groups=groups, tier=tier)]

    # doctor checks exactly the selection
    assert [n for n, _ok, _msg in download.verify_models(groups, tier=tier)] == expected

    # download installs exactly the selection
    seen: list[str] = []
    monkeypatch.setattr(
        download, "download_one", lambda artifact, **kw: seen.append(artifact.dest)
    )
    manifest = download.download_all(groups=groups, tier=tier)
    assert seen == expected
    assert set(manifest) == set(expected)

    # support reports the same set as present once it exists
    assert download.models_present(cfg, tier=tier) is (not expected)
    for dest in expected:
        path = models / dest
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")
    assert download.models_present(cfg, tier=tier) is True


def test_custom_models_dir_keeps_its_own_manifest(tmp_path, monkeypatch) -> None:
    models = tmp_path / "custom" / "models"
    artifact = _local_artifact(tmp_path, "one", group="stt")
    monkeypatch.setattr(download, "MODELS_DIR", models)
    monkeypatch.setattr(download, "ARTIFACTS", (artifact,))
    monkeypatch.setattr(download, "required_groups", lambda cfg: {"stt"})

    manifest = download.download_all(tier="entry_cpu")

    saved = models / "manifest.json"
    assert saved.exists()
    assert set(manifest) == {artifact.dest}
    assert (models / artifact.dest).exists()
    data = json.loads(saved.read_text(encoding="utf-8"))
    assert set(data) == {artifact.dest}
    assert data[artifact.dest]["sha256"] is None
    # A second run reuses the record instead of downloading again.
    assert download.download_all(tier="entry_cpu") == manifest


def test_explicit_tier_override_on_gpu_hardware_uses_the_lower_tier(
    tmp_path, monkeypatch
) -> None:
    artifacts = (
        _local_artifact(tmp_path, "shared"),
        _local_artifact(tmp_path, "cpu", tiers=frozenset({"entry_cpu"})),
        _local_artifact(tmp_path, "mid", tiers=frozenset({"mid_tier"})),
        _local_artifact(tmp_path, "gpu", tiers=frozenset({"gpu_ultra"})),
    )
    monkeypatch.setattr(download, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(download, "ARTIFACTS", artifacts)
    monkeypatch.setattr(
        "aivoice.hardware.detect_hardware", lambda: _hardware("gpu_ultra")
    )
    seen: list[str] = []
    monkeypatch.setattr(
        download, "download_one", lambda artifact, **kw: seen.append(artifact.dest)
    )

    download.download_all(only="llm", tier="entry_cpu")

    assert seen == ["shared.bin", "cpu.bin"]
