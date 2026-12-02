# Windows 11 Guide

> **Status:** native Windows audio routing is implemented in
> `aivoice/audio/windows_io.py` and exercised by `tests/test_windows_io.py`,
> but it has **not** been verified on real Windows 11 hardware in this
> repository. The fully-tested path remains **WSL2 (Ubuntu 24.04)**. Treat
> native Windows as a best-effort, community-validated option and report
> problems with `aivoice support` output.

## What works today

- Python 3.10-3.13 on Windows (CPython from python.org or the Microsoft Store).
- `aivoice once in.wav -o out.wav` (file processing needs no audio server).
- `aivoice say`, `aivoice bench`, `aivoice doctor`, `aivoice download`.
- Device enumeration and VB-CABLE detection via `aivoice.audio.windows_io`.
- The first-run wizard: `aivoice setup --simulate --non-interactive` on a
  headless box.

## What is not verified

- Live capture/playback through PortAudio on Windows 11.
- Virtual-microphone routing end to end with Discord/Zoom/Teams.
- The native (non-WSL2) installer; use the manual steps below.

If you need guaranteed live audio today, use **WSL2** (see
`docs/TROUBLESHOOTING.md`).

## Prerequisites

1. Python 3.10-3.13 (64-bit) from https://www.python.org/downloads/windows/
   - Check "Add python.exe to PATH" during install.
2. PortAudio / sounddevice: `pip install sounddevice` pulls a prebuilt wheel
   that bundles PortAudio; no separate install is needed on Windows.
3. **VB-CABLE** (virtual microphone driver) from https://vb-audio.com/Cable/
   - Free donationware. Installer requires **Administrator privileges**.
   - Reboot after installation so the driver registers "CABLE Input"/"CABLE Output".

## Installation (manual)

Open PowerShell as your normal user (not Administrator) and run:

```powershell
python -m venv $env:USERPROFILE\.aivoice-venv
& $env:USERPROFILE\.aivoice-venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -r requirements-piper.txt
pip install -e .
aivoice download
```

Optional LLM (Qwen2.5, grammar/translation):

```powershell
pip install -r requirements-optional.txt  # if present
# or
pip install llama-cpp-python
aivoice download --only llm
```

## Audio device routing (VB-CABLE)

KlangPipe's Windows story mirrors the Linux one but through VB-CABLE:

| Step | Device | Why |
|---|---|---|
| 1. Physical microphone | Your real mic | KlangPipe captures from it. |
| 2. KlangPipe output | `CABLE Input (VB-Audio Virtual Cable)` | Processed audio is played here. |
| 3. Discord/Zoom/Teams input | `CABLE Output (VB-Audio Virtual Cable)` | The app sees this as a microphone. |
| 4. Discord/Zoom/Teams output | Your headphones/speakers | So you hear the other party. |

Verify detection:

```powershell
aivoice devices
python -c "from aivoice.audio import windows_io as w; import json; print(json.dumps(w.diagnose(), indent=2))"
```

If VB-CABLE is not detected, install/reinstall the driver (Administrator) and
reboot, then re-run `aivoice devices`.

## Discord setup procedure

1. Start KlangPipe: `aivoice run --profile fast_call`
   (or `--profile accurate_rewrite` if the LLM is installed).
2. In KlangPipe, select your physical microphone as input and
   `CABLE Input (VB-Audio Virtual Cable)` as output.
3. Open Discord -> Settings -> Voice & Video.
4. Input Device: `CABLE Output (VB-Audio Virtual Cable)`.
5. Output Device: your headphones.
6. Use Discord's "Let's Check" mic test: speak and confirm the processed
   voice is heard.
7. Join a voice channel with a second account/device and verify latency and
   stability for at least 2 minutes.

## First-run wizard

```powershell
aivoice setup --simulate --non-interactive   # headless/CI
aivoice setup                                # interactive
```

## Known limitations on Windows

- No native Windows virtual-microphone creation tool equivalent to
  `scripts/virtual_mic.sh`; VB-CABLE must be installed manually.
- Auto-profile (`aivoice profile --watch`) uses `pygetwindow` on Windows; install
  it separately if you want focus-based profile switching: `pip install pygetwindow`.
- Global push-to-talk key capture may require running as Administrator.
- `aivoice inbound` (monitor capture) is Linux/PulseAudio-specific and is not
  available on native Windows.
- Native Windows paths have not been exercised end-to-end in CI; the Linux/macOS
  jobs are the release gate.

## Troubleshooting

- `sounddevice` import fails: reinstall with `pip install --force-reinstall sounddevice`.
- PortAudio error "Invalid input parameters": run `aivoice devices` and pass
  the exact device name with `--input-device` / `--output-device`.
- VB-CABLE missing: install as Administrator, reboot, re-check `aivoice devices`.
- Permission errors on global hotkeys: run the terminal as Administrator.
- For everything else, `aivoice doctor` and `aivoice support` collect the
  relevant diagnostics.
