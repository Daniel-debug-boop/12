from __future__ import annotations

import json
from pathlib import Path

import yaml

from aivoice import cli
from aivoice.config import Config
from aivoice.setup_wizard import (
    SimulatedProbe,
    check_prerequisites,
    config_target,
    pick_input,
    pick_output,
    run_setup,
    state_target,
    verify_llm,
    verify_tts,
)


class EmptyProbe(SimulatedProbe):
    def inputs(self) -> list[str]:
        return []

    def outputs(self) -> list[str]:
        return []


def test_prerequisites_in_simulated_mode_pass() -> None:
    steps = check_prerequisites(simulate=True)
    assert steps and all(step.ok for step in steps)


def test_device_selection_prefers_physical_in_and_virtual_out() -> None:
    probe = SimulatedProbe()
    assert pick_input(probe.inputs()) == "Simulated Microphone"
    assert pick_output(probe.outputs()) == "AI_Virtual_Mic"


def test_simulated_verifications_succeed() -> None:
    cfg = Config()
    assert verify_tts(cfg, simulate=True).ok
    assert verify_llm(cfg, simulate=True).ok


def test_llm_step_is_skipped_when_disabled() -> None:
    cfg = Config()
    cfg.llm.enabled = False
    step = verify_llm(cfg)
    assert step.skipped and step.ok


def test_full_first_run_writes_a_valid_config(tmp_path: Path) -> None:
    result = run_setup(Config(), simulate=True, non_interactive=True, root=tmp_path)

    assert result.ok, [s for s in result.steps if not s.acceptable]
    assert result.written
    assert result.config_path == config_target(tmp_path)
    assert result.state_path == state_target(tmp_path)

    data = yaml.safe_load(result.config_path.read_text(encoding="utf-8"))
    assert data["audio"]["input_device"] == "Simulated Microphone"
    assert data["audio"]["output_device"] == "AI_Virtual_Mic"
    assert data["tts"]["backend"] == "kokoro"

    state = json.loads(result.state_path.read_text(encoding="utf-8"))
    assert state["simulated"] is True
    assert state["choices"]["audio.input_device"] == "Simulated Microphone"
    assert state["steps"]


def test_setup_is_idempotent(tmp_path: Path) -> None:
    run_setup(Config(), simulate=True, root=tmp_path)
    first = config_target(tmp_path).read_bytes()

    second_result = run_setup(Config(), simulate=True, root=tmp_path)
    assert second_result.written
    assert config_target(tmp_path).read_bytes() == first


def test_existing_values_are_kept_as_defaults(tmp_path: Path) -> None:
    cfg = Config()
    cfg.audio.input_device = "USB Mic"
    run_setup(cfg, simulate=True, root=tmp_path, input_device="USB Mic")
    data = yaml.safe_load(config_target(tmp_path).read_text(encoding="utf-8"))
    assert data["audio"]["input_device"] == "USB Mic"


def test_missing_devices_block_the_write(tmp_path: Path) -> None:
    result = run_setup(
        Config(), simulate=True, non_interactive=True, root=tmp_path, probe=EmptyProbe()
    )

    assert not result.ok
    assert not result.written
    assert not config_target(tmp_path).exists()
    failed = {step.name for step in result.failures()}
    assert {"audio input", "audio output"} <= failed
    assert all(step.remedy for step in result.failures())


def test_skip_flags_reduce_checks_but_still_write(tmp_path: Path) -> None:
    result = run_setup(
        Config(), simulate=True, root=tmp_path, skip_tts=True, skip_llm=True
    )
    assert result.written
    skipped = [s.name for s in result.steps if s.skipped]
    assert "tts synthesis" in skipped and "llm backend" in skipped


def test_no_temp_files_left_behind(tmp_path: Path) -> None:
    run_setup(Config(), simulate=True, root=tmp_path)
    leftovers = [p.name for p in (tmp_path / "config").iterdir() if p.name.startswith(".setup-")]
    assert leftovers == []


def test_writer_is_atomic_on_failure(tmp_path: Path, monkeypatch) -> None:
    """A crash during the write must leave the previous config intact."""
    target = config_target(tmp_path)
    target.parent.mkdir(parents=True)
    target.write_text("audio:\n  input_device: keep-me\n", encoding="utf-8")

    import aivoice.setup_wizard as wizard

    def boom(*_a, **_k):
        raise OSError("disk full")

    monkeypatch.setattr(wizard, "_atomic_write", boom)
    try:
        run_setup(Config(), simulate=True, root=tmp_path)
    except OSError:
        pass
    assert "keep-me" in target.read_text(encoding="utf-8")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def test_cli_setup_simulated(tmp_path: Path, capsys) -> None:
    code = cli.main(
        ["setup", "--simulate", "--non-interactive", "--root", str(tmp_path)]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "config written" in out
    assert "aivoice setup" in out or "next:" in out
    assert config_target(tmp_path).exists()


def test_cli_setup_json(tmp_path: Path, capsys) -> None:
    assert cli.main(
        ["setup", "--simulate", "--non-interactive", "--json", "--root", str(tmp_path)]
    ) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True and payload["written"] is True
    assert payload["steps"]


def test_cli_setup_reports_failure_without_writing(tmp_path: Path, capsys) -> None:
    # A bogus input device is accepted by the probe only if it exists; force a
    # failure by pointing at a nonexistent root that cannot be created.
    blocker = tmp_path / "blocker"
    blocker.write_text("not a directory", encoding="utf-8")
    code = cli.main(
        ["setup", "--simulate", "--non-interactive", "--root", str(blocker / "sub")]
    )
    assert code == 1
    assert "not written" in capsys.readouterr().out
