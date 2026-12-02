"""Native Windows audio routing (sounddevice + VB-CABLE).

AIVoice's virtual-microphone story on Linux is PulseAudio/PipeWire. On
Windows 10/11 we instead route through VB-CABLE: capture the real microphone,
process it, and play the cleaned audio into the VB-CABLE *input* device so
that Discord/Zoom/Teams see "CABLE Output" as a microphone.

This module is importable on every platform; sounddevice is imported lazily so
that the rest of the package keeps working without it.
"""

from __future__ import annotations

import sys
from typing import Any


def is_windows() -> bool:
    return sys.platform.startswith("win")


def _sd():
    try:
        import sounddevice as sd

        return sd
    except Exception as exc:  # pragma: no cover - environment dependent
        raise RuntimeError(
            "sounddevice is not installed; `pip install sounddevice`"
        ) from exc


def list_devices() -> list[dict[str, Any]]:
    """Return sounddevice's device list as plain dicts."""
    sd = _sd()
    out: list[dict[str, Any]] = []
    for idx, dev in enumerate(sd.query_devices()):
        out.append(
            {
                "index": idx,
                "name": dev["name"],
                "max_input": dev["max_input_channels"],
                "max_output": dev["max_output_channels"],
                "default_samplerate": dev["default_samplerate"],
            }
        )
    return out


def list_input_devices() -> list[dict[str, Any]]:
    return [d for d in list_devices() if d["max_input"] > 0]


def list_output_devices() -> list[dict[str, Any]]:
    return [d for d in list_devices() if d["max_output"] > 0]


def _name(dev: dict[str, Any]) -> str:
    return str(dev.get("name", "")).lower()


def find_vb_cable() -> dict[str, Any] | None:
    """Locate the VB-CABLE input/output pair, or None if not installed.

    Returns a dict with ``input`` (the device apps read from, "CABLE Output")
    and ``output`` (the device we play into, "CABLE Input"). Either side may
    be ``None`` when only one half is present.
    """
    devs = list_devices()
    cable_in = None  # device apps read from (CABLE Output)
    cable_out = None  # device we play into (CABLE Input)
    # Prefer explicit "CABLE Output"/"CABLE Input" names; fall back to any
    # device whose name contains "cable".
    for d in devs:
        name = _name(d)
        if "cable" not in name:
            continue
        if "output" in name and d["max_input"] > 0 and cable_in is None:
            cable_in = d
        elif "input" in name and d["max_output"] > 0 and cable_out is None:
            cable_out = d
    # Fallback for drivers that do not split input/output in the name.
    for d in devs:
        name = _name(d)
        if "cable" not in name:
            continue
        if cable_in is None and d["max_input"] > 0:
            cable_in = d
        if cable_out is None and d["max_output"] > 0:
            cable_out = d
    if cable_in is None and cable_out is None:
        return None
    return {"input": cable_in, "output": cable_out}


def vb_cable_instructions() -> str:
    found = find_vb_cable()
    if found is None:
        return (
            "VB-CABLE not detected. Install it from https://vb-audio.com/Cable/ "
            "(free, donationware), then re-run. After install, select "
            "'CABLE Output (VB-Audio Virtual Cable)' as your microphone in the "
            "target app. Administrator privileges are required for the driver "
            "installation."
        )
    cable_in = found.get("input")
    cable_out = found.get("output")
    lines = ["VB-CABLE detected."]
    if cable_in is not None:
        lines.append(
            f"Capture side for Discord/Zoom/Teams: '{cable_in['name']}' "
            "(select this as the microphone in the target app)."
        )
    if cable_out is not None:
        lines.append(
            f"Playback target for KlangPipe: '{cable_out['name']}' "
            "(KlangPipe plays processed audio here)."
        )
    if cable_in is None or cable_out is None:
        lines.append(
            "Only one half of the VB-CABLE pair was found; reinstall the "
            "driver or check the Windows sound settings."
        )
    return " ".join(lines)


def diagnose() -> dict[str, Any]:
    """Return a JSON-friendly diagnostic snapshot for support bundles."""
    try:
        devices = list_devices()
    except (RuntimeError, OSError) as exc:  # pragma: no cover - environment dependent
        return {"platform": sys.platform, "error": str(exc), "devices": []}
    found = find_vb_cable()
    return {
        "platform": sys.platform,
        "is_windows": is_windows(),
        "device_count": len(devices),
        "input_devices": [d["name"] for d in devices if d["max_input"] > 0],
        "output_devices": [d["name"] for d in devices if d["max_output"] > 0],
        "vb_cable": found,
        "vb_cable_instructions": vb_cable_instructions(),
    }


def make_stream(
    callback,
    samplerate: int = 16000,
    blocksize: int = 512,
    input_device=None,
    output_device=None,
):
    """Create a full-duplex sounddevice stream (mic -> callback -> VB-CABLE).

    ``callback`` receives (in_data, out_data, frames, time, status) and must fill
    out_data with the processed samples.
    """
    sd = _sd()
    return sd.Stream(
        samplerate=samplerate,
        blocksize=blocksize,
        dtype="float32",
        channels=1,
        device=(input_device, output_device),
        callback=callback,
    )


__all__ = [
    "diagnose",
    "find_vb_cable",
    "is_windows",
    "list_devices",
    "list_input_devices",
    "list_output_devices",
    "make_stream",
    "vb_cable_instructions",
]
