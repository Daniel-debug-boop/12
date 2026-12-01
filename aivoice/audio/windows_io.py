"""Native Windows audio routing (sounddevice + VB-CABLE).

AIVoice's virtual-microphone story on Linux is PulseAudio/PipeWire. On
Windows 10/11 we instead route through VB-CABLE: capture the real microphone,
process it, and play the cleaned audio into the VB-CABLE *input* device so
that Discord/Zoom/Upwork see "CABLE Output" as a microphone.

This module is importable on every platform; sounddevice is imported lazily so
that the rest of the package keeps working without it.
"""

from __future__ import annotations

import sys
from typing import Any, Dict, List, Optional


def is_windows() -> bool:
    return sys.platform.startswith("win")


def _sd():
    try:
        import sounddevice as sd  # type: ignore

        return sd
    except Exception as exc:  # pragma: no cover - environment dependent
        raise RuntimeError(
            "sounddevice is not installed; `pip install sounddevice`"
        ) from exc


def list_devices() -> List[Dict[str, Any]]:
    """Return sounddevice's device list as plain dicts."""
    sd = _sd()
    out: List[Dict[str, Any]] = []
    for idx, dev in enumerate(sd.query_devices()):
        out.append({"index": idx, "name": dev["name"], "max_input": dev["max_input_channels"],
                    "max_output": dev["max_output_channels"], "default_samplerate": dev["default_samplerate"]})
    return out


def find_vb_cable() -> Optional[Dict[str, Any]]:
    """Locate the VB-CABLE input/output pair, or None if not installed."""
    devs = list_devices()
    cable_in = None  # device apps read from (CABLE Output)
    cable_out = None  # device we play into (CABLE Input)
    for d in devs:
        name = d["name"].lower()
        if "cable" in name and d["max_input"] > 0 and cable_in is None:
            # Prefer "CABLE Output" as the capture side
            if "output" in name or "cable" in name:
                cable_in = d
        if "cable" in name and d["max_output"] > 0 and cable_out is None:
            if "input" in name or "cable" in name:
                cable_out = d
    if cable_in is None and cable_out is None:
        return None
    return {"input": cable_in, "output": cable_out}


def vb_cable_instructions() -> str:
    if find_vb_cable() is None:
        return (
            "VB-CABLE not detected. Install it from https://vb-audio.com/Cable/ "
            "(free, donationware), then re-run. After install, select "
            "'CABLE Output (VB-Audio Virtual Cable)' as your microphone in the target app."
        )
    return (
        "VB-CABLE detected. Route processed audio to the 'CABLE Input' device; "
        "select 'CABLE Output' as the microphone in Discord/Zoom/Upwork."
    )


def make_stream(callback, samplerate: int = 16000, blocksize: int = 512,
                input_device=None, output_device=None):
    """Create a full-duplex sounddevice stream (mic -> callback -> VB-CABLE).

    `callback` receives (in_data, out_data, frames, time, status) and must fill
    out_data with the processed samples.
    """
    sd = _sd()
    return sd.Stream(samplerate=samplerate, blocksize=blocksize,
                     dtype="float32", channels=1,
                     device=(input_device, output_device), callback=callback)


__all__ = ["is_windows", "list_devices", "find_vb_cable",
           "vb_cable_instructions", "make_stream"]