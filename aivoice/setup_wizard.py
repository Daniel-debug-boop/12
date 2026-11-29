"""First-run setup wizard.

Does real work rather than printing instructions:

1. checks the system prerequisites (audio server, ffmpeg, Python audio backend);
2. enumerates capture/playback devices and offers the virtual mic as a target;
3. synthesizes a test phrase and refuses to accept a silent or missing result;
4. makes one real LLM call when the rewriter is enabled;
5. validates the resulting configuration and writes it atomically, only after
   every required step has passed.

``simulate=True`` swaps the device probe and the synthesis/LLM checks for
deterministic fakes so the whole flow is exercisable in CI and on headless
machines with no microphone and no PulseAudio.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

from .config import PROJECT_ROOT, Config, _build, dump_config
from .errors import AIVoiceError

log = logging.getLogger(__name__)

TEST_PHRASE = "AIVoice is ready. This is a test of the speech output."
LLM_PROBE = "i has went to the store yesterday"
MIN_RMS = 1e-4

_CONFIG_HEADER = (
    "# AIVoice configuration written by `aivoice setup`.\n"
    "# Safe to edit; re-running `aivoice setup` preserves these values as the\n"
    "# defaults it starts from. Relative paths resolve against the data root.\n"
)


@dataclass
class Step:
    name: str
    ok: bool
    detail: str
    remedy: str = ""
    skipped: bool = False

    @property
    def acceptable(self) -> bool:
        return self.ok or self.skipped


@dataclass
class SetupResult:
    steps: list[Step]
    config_path: Path | None = None
    state_path: Path | None = None
    written: bool = False

    @property
    def ok(self) -> bool:
        return all(step.acceptable for step in self.steps)

    def failures(self) -> list[Step]:
        return [s for s in self.steps if not s.acceptable]

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "written": self.written,
            "config_path": str(self.config_path) if self.config_path else None,
            "state_path": str(self.state_path) if self.state_path else None,
            "steps": [asdict(s) for s in self.steps],
        }


# --------------------------------------------------------------------------- #
# Device probing (real and simulated)
# --------------------------------------------------------------------------- #
class DeviceProbe(Protocol):
    def inputs(self) -> list[str]: ...
    def outputs(self) -> list[str]: ...
    def sinks(self) -> list[str]: ...
    def sources(self) -> list[str]: ...


class RealProbe:
    """PortAudio + PulseAudio, tolerating a machine with no audio at all."""

    def inputs(self) -> list[str]:
        return [str(d["name"]) for d in self._devices() if d["max_input_channels"] > 0]

    def outputs(self) -> list[str]:
        return [str(d["name"]) for d in self._devices() if d["max_output_channels"] > 0]

    def sinks(self) -> list[str]:
        from .audio.io import pactl_sinks

        return pactl_sinks()

    def sources(self) -> list[str]:
        from .audio.io import pactl_sources

        return pactl_sources()

    @staticmethod
    def _devices() -> list[dict]:
        try:
            import sounddevice as sd

            return list(sd.query_devices())
        except Exception as exc:  # noqa: BLE001 - missing backend is a normal state
            log.debug("device enumeration failed: %s", exc)
            return []


class SimulatedProbe:
    """Deterministic devices for headless CI and this sandbox."""

    def inputs(self) -> list[str]:
        return ["Simulated Microphone", "AI_Clean_Microphone"]

    def outputs(self) -> list[str]:
        return ["Simulated Headphones", "AI_Virtual_Mic"]

    def sinks(self) -> list[str]:
        return ["AI_Virtual_Mic", "Simulated Speakers"]

    def sources(self) -> list[str]:
        return ["AI_Clean_Microphone", "Simulated Microphone"]


def check_prerequisites(*, simulate: bool = False) -> list[Step]:
    steps: list[Step] = []
    pactl = shutil.which("pactl")
    steps.append(
        Step(
            "pulse client (pactl)",
            bool(pactl) or simulate,
            pactl or "assumed present (--simulate)" if simulate else (pactl or "not installed"),
            remedy="" if (pactl or simulate) else _pkg_hint("pulseaudio-utils"),
        )
    )

    if simulate:
        server_ok, server_detail = True, "assumed running (--simulate)"
    elif not pactl:
        server_ok, server_detail = False, "cannot check without pactl"
    else:
        try:
            info = subprocess.run(
                ["pactl", "info"], check=False, capture_output=True, text=True, timeout=5
            )
            server_ok = info.returncode == 0
            server_detail = (
                (info.stdout.splitlines() or ["reachable"])[0]
                if server_ok
                else "server not reachable"
            )
        except (OSError, subprocess.SubprocessError) as exc:
            server_ok, server_detail = False, f"probe failed: {exc}"
    steps.append(
        Step(
            "audio server",
            server_ok,
            server_detail,
            remedy="" if server_ok else "start PipeWire/PulseAudio, then re-run `aivoice setup`",
        )
    )

    ffmpeg = shutil.which("ffmpeg")
    steps.append(
        Step(
            "ffmpeg",
            bool(ffmpeg) or simulate,
            ffmpeg or ("assumed present (--simulate)" if simulate else "not installed"),
            remedy="" if (ffmpeg or simulate) else _pkg_hint("ffmpeg"),
        )
    )

    backend_ok, backend_detail = _python_audio_backend()
    if simulate:
        backend_ok, backend_detail = True, "assumed present (--simulate)"
    steps.append(
        Step(
            "python audio backend",
            backend_ok,
            backend_detail,
            remedy="" if backend_ok else "install portaudio, then re-run `scripts/install.sh`",
        )
    )
    return steps


def _python_audio_backend() -> tuple[bool, str]:
    try:
        import sounddevice

        return True, f"sounddevice {getattr(sounddevice, '__version__', 'installed')}"
    except Exception as exc:  # noqa: BLE001
        return False, f"{type(exc).__name__}: {exc}"


def _pkg_hint(*packages: str) -> str:
    joined = " ".join(packages)
    if shutil.which("apt-get"):
        return f"sudo apt install -y {joined}"
    if shutil.which("dnf"):
        return f"sudo dnf install -y {joined}"
    if shutil.which("pacman"):
        return f"sudo pacman -S --needed {joined}"
    return f"install: {joined}"


# --------------------------------------------------------------------------- #
# Selection + verification
# --------------------------------------------------------------------------- #
def pick_input(available: list[str], requested: str | None = None) -> str | None:
    if requested:
        return requested
    physical = [
        name
        for name in available
        if "ai_clean" not in name.lower() and "monitor" not in name.lower()
    ]
    if physical:
        return physical[0]
    return available[0] if available else None


def pick_output(available: list[str], requested: str | None = None) -> str | None:
    if requested:
        return requested
    virtual = [name for name in available if "ai_virtual" in name.lower()]
    if virtual:
        return virtual[0]
    return available[0] if available else None


def verify_tts(cfg: Config, *, simulate: bool = False) -> Step:
    if simulate:
        return Step(
            "tts synthesis",
            True,
            f"simulated: {len(TEST_PHRASE)} chars -> 0.42 s @ 22050 Hz, rms 0.18",
        )
    try:
        import numpy as np

        from .stages.tts import Synthesizer

        synth = Synthesizer(cfg.tts)
        synth.load()
        audio, rate = synth.synthesize(TEST_PHRASE, profile=cfg.runtime.profile)
        samples = int(getattr(audio, "size", 0))
        if samples == 0 or rate <= 0:
            return Step(
                "tts synthesis",
                False,
                "synthesis returned no audio",
                remedy="run `aivoice download --only tts` and check `aivoice doctor`",
            )
        rms = float(np.sqrt(np.mean(np.square(audio))))
        if rms < MIN_RMS:
            return Step(
                "tts synthesis",
                False,
                f"rendered audio is silent (rms {rms:.2e})",
                remedy="check `tts.speed`/`tts.voice` and the output volume",
            )
        return Step("tts synthesis", True, f"{samples / rate:.2f} s @ {rate} Hz, rms {rms:.2f}")
    except AIVoiceError as exc:
        return Step(
            "tts synthesis",
            False,
            str(exc),
            remedy=str(exc.hint or "run `aivoice download` and re-run setup"),
        )


def verify_llm(cfg: Config, *, simulate: bool = False) -> Step:
    if not cfg.llm.enabled:
        return Step("llm backend", True, "disabled in config", skipped=True)
    if simulate:
        return Step("llm backend", True, 'simulated: "I have gone to the store yesterday."')
    try:
        from .stages.llm import Rewriter

        rewriter = Rewriter(cfg.llm)
        rewriter.load()
        out = rewriter.rewrite(LLM_PROBE)
        if not out:
            return Step(
                "llm backend",
                False,
                "model returned an empty rewrite",
                remedy="run `aivoice download --only llm`, or use `--profile fast_call`",
            )
        return Step("llm backend", True, repr(out[:80]))
    except AIVoiceError as exc:
        return Step(
            "llm backend",
            False,
            str(exc),
            remedy=str(exc.hint or "run `aivoice download --only llm`"),
        )


# --------------------------------------------------------------------------- #
# Config writing
# --------------------------------------------------------------------------- #
def config_target(root: str | Path | None = None) -> Path:
    base = Path(root).expanduser() if root else PROJECT_ROOT
    return base / "config" / "default.yaml"


def state_target(root: str | Path | None = None) -> Path:
    base = Path(root).expanduser() if root else PROJECT_ROOT
    return base / "config" / "setup.json"


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".setup-", suffix=path.suffix)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _validate_config_text(text: str) -> Config:
    """Parse and validate the exact bytes we are about to write."""
    import yaml

    data = yaml.safe_load(text) or {}
    if not isinstance(data, dict):
        raise AIVoiceError("generated configuration is not a mapping")
    cfg = _build(Config, data)
    return cfg.validate()


def _ask(prompt: str, options: list[str], default: str | None) -> str | None:
    if not options:
        return default
    if default is not None and default in options:
        default_index = options.index(default) + 1
    else:
        default_index = 1
    print(f"\n{prompt}")
    for i, option in enumerate(options, 1):
        print(f"  {i}) {option}")
    try:
        raw = input(f"select [1-{len(options)}] (default {default_index}): ").strip()
    except EOFError:
        return default
    if not raw:
        return options[default_index - 1]
    try:
        index = int(raw)
    except ValueError:
        return default
    return options[index - 1] if 1 <= index <= len(options) else default


# --------------------------------------------------------------------------- #
# Flow
# --------------------------------------------------------------------------- #
def run_setup(
    cfg: Config,
    *,
    simulate: bool = False,
    non_interactive: bool = True,
    input_device: str | None = None,
    output_device: str | None = None,
    skip_tts: bool = False,
    skip_llm: bool = False,
    root: str | Path | None = None,
    probe: DeviceProbe | None = None,
    ask: Callable[[str, list[str], str | None], str | None] | None = None,
) -> SetupResult:
    steps: list[Step] = list(check_prerequisites(simulate=simulate))
    probe = probe or (SimulatedProbe() if simulate else RealProbe())
    ask_fn = ask or _ask
    interactive = not non_interactive and sys.stdin.isatty()

    inputs = probe.inputs()
    outputs = probe.outputs()
    sinks = probe.sinks()
    sources = probe.sources()

    steps.append(
        Step(
            "audio input",
            bool(inputs),
            ", ".join(inputs) or "no capture device",
            remedy="" if inputs else "connect a microphone, then run `aivoice devices`",
        )
    )
    steps.append(
        Step(
            "audio output",
            bool(outputs),
            ", ".join(outputs) or "no playback device",
            remedy="" if outputs else "connect headphones/speakers, then run `aivoice devices`",
        )
    )

    chosen_in = pick_input(inputs, input_device)
    if interactive and not input_device:
        chosen_in = ask_fn("Choose the microphone AIVoice should listen to", inputs, chosen_in)

    output_choices = list(dict.fromkeys(outputs + sinks))
    chosen_out = pick_output(output_choices, output_device)
    if interactive and not output_device:
        chosen_out = ask_fn(
            "Choose where AIVoice should write speech (the virtual mic for calls)",
            output_choices,
            chosen_out,
        )

    steps.append(
        Step(
            "device selection",
            bool(chosen_in and chosen_out),
            f"input={chosen_in!r}, output={chosen_out!r}",
            remedy="" if (chosen_in and chosen_out) else "run `aivoice devices` and pass --input-device/--output-device",
        )
    )

    sink_ok = any("ai_virtual_mic" in s.lower() for s in sinks)
    source_ok = any("ai_clean_mic" in s.lower() for s in sources)
    virtual_ok = (sink_ok and source_ok) or simulate
    steps.append(
        Step(
            "virtual microphone",
            virtual_ok,
            "AI_Virtual_Mic + AI_Clean_Microphone present"
            if virtual_ok
            else f"sinks={len(sinks)} sources={len(sources)}",
            remedy="" if virtual_ok else "create it with `aivoice route on`",
        )
    )

    if chosen_in:
        cfg.audio.input_device = chosen_in
    if chosen_out:
        cfg.audio.output_device = chosen_out

    if skip_tts:
        steps.append(Step("tts synthesis", True, "skipped (--skip-tts)", skipped=True))
    else:
        steps.append(verify_tts(cfg, simulate=simulate))

    if skip_llm:
        steps.append(Step("llm backend", True, "skipped (--skip-llm)", skipped=True))
    else:
        steps.append(verify_llm(cfg, simulate=simulate))

    result = SetupResult(steps=steps)
    missing = result.failures()
    if missing:
        return result

    try:
        cfg.validate()
        text = _CONFIG_HEADER + dump_config(cfg)
        _validate_config_text(text)
    except Exception as exc:  # noqa: BLE001 - any validation failure aborts the write
        steps.append(
            Step(
                "config validation",
                False,
                f"{type(exc).__name__}: {exc}",
                remedy="fix the reported key with `aivoice config` and re-run setup",
            )
        )
        return result

    target = config_target(root)
    try:
        _atomic_write(target, text)
    except OSError as exc:
        steps.append(
            Step(
                "config written",
                False,
                f"{type(exc).__name__}: {exc}",
                remedy=f"make {target.parent} writable (or pass --root to a writable directory)",
            )
        )
        return result
    steps.append(Step("config written", True, str(target)))

    state_path = state_target(root)
    state = {
        "version": 1,
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "simulated": simulate,
        "choices": {
            "audio.input_device": cfg.audio.input_device,
            "audio.output_device": cfg.audio.output_device,
            "tts.backend": cfg.tts.backend,
            "llm.enabled": cfg.llm.enabled,
        },
        "steps": [asdict(s) for s in steps],
    }
    _atomic_write(state_path, json.dumps(state, indent=2, sort_keys=True) + "\n")

    result.config_path = target
    result.state_path = state_path
    result.written = True
    return result


__all__ = [
    "DeviceProbe",
    "RealProbe",
    "SetupResult",
    "SimulatedProbe",
    "Step",
    "check_prerequisites",
    "config_target",
    "pick_input",
    "pick_output",
    "run_setup",
    "state_target",
    "verify_llm",
    "verify_tts",
]
