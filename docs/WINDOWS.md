# Windows 11 Guide

> **Status (2026-12-03):** native Windows audio routing is implemented in
> `aivoice/audio/windows_io.py` and covered by `tests/test_windows_io.py`,
> but it has **not** been verified on real Windows 11 hardware with VB-CABLE.
> The fully-tested path remains **WSL2 (Ubuntu 24.04)**. Treat native Windows
> as a best-effort, community-validated option and report problems with
> `aivoice support` output.
>
> The free h2.nexus 15-minute Windows tier (https://h2.nexus/cli) was tried.
> It only offers **Windows Server 2012 R2** (not Windows 11) as a
> browser-streamed VNC desktop with **no audio hardware**, and its VNC canvas
> cannot be driven non-interactively. It therefore cannot exercise PortAudio
> capture/playback or VB-CABLE. See
> [Verification status](#verification-status) for exactly what was and was not
> checked.

## What works today

- Python 3.10-3.13 on Windows (CPython from python.org or the Microsoft Store).
- `aivoice once in.wav -o out.wav` (file processing needs no audio server).
- `aivoice say`, `aivoice bench`, `aivoice doctor`, `aivoice download`.
- Device enumeration and VB-CABLE detection code paths in
  `aivoice.audio.windows_io` (unit-tested with synthetic device lists; not yet
  run against a real PortAudio device table).
- The first-run wizard: `aivoice setup --simulate --non-interactive` on a
  headless box.

## What is not verified

- Live capture/playback through PortAudio on Windows 11.
- Virtual-microphone routing end to end with Discord/Zoom/Teams.
- The native (non-WSL2) installer; use the manual steps below.

If you need guaranteed live audio today, use **WSL2** (see
`docs/TROUBLESHOOTING.md`).

## Verification status

Recorded 2026-12-03. This is the current state, not a pass badge.

| Check | Result |
|---|---|
| `pytest tests/test_windows_io.py` (Linux, mocked `sounddevice`) | **5 passed** |
| Import `windows_io` on Windows | **not run** |
| `aivoice devices` on Windows 11 | **not run** |
| `windows_io.diagnose()` sees VB-CABLE | **not run** |
| Live mic -> process -> `CABLE Input` playback | **not run** |
| Discord/Zoom/Teams sees `CABLE Output` as the mic | **not run** |
| `scripts/install_windows.ps1` end to end | **not run** |

What was tried: the h2.nexus free tier booted Windows Server 2012 R2 and
its desktop was visible, but none of the "not run" rows could be executed.
It is not Windows 11, the ephemeral VM has no audio devices for VB-CABLE to
route, and the browser VNC canvas does not accept scripted input. That is a
limitation of the test environment, not evidence that the Windows code is
broken.

To close the "not run" rows, run the procedure below on a real Windows 11
machine and replace them with the output.

## How to verify on real Windows 11 (about 10 minutes)

On a Windows 11 machine with Python 3.10-3.13 and VB-CABLE installed and
rebooted, run in PowerShell:

```powershell
# 1. Import and versions (no audio hardware needed)
python -c "import aivoice, sounddevice; print('aivoice', aivoice.__version__, '| sounddevice', sounddevice.__version__)"

# 2. Platform and device detection
python -c "from aivoice.audio import windows_io as w; import json; print(json.dumps(w.diagnose(), indent=2))"

# 3. CLI wiring
aivoice devices
aivoice doctor
aivoice route status
```

Expected on a correct install:

- `diagnose()` reports `"platform": "win32"` and `"is_windows": true`.
- `input_devices` and `output_devices` are non-empty.
- `vb_cable.input.name` contains `CABLE Output` and
  `vb_cable.output.name` contains `CABLE Input`.
- `aivoice doctor` prints the `vb-cable` row as detected (not "not found").
- `aivoice route status` prints the VB-CABLE instructions.

Then verify audio actually flows:

```powershell
# 4. Render a file (works with no cable)
aivoice say "windows cable test" -o cable-test.wav

# 5. Play it into the cable and confirm the device used
python -c "import soundfile as sf, sounddevice as sd; from aivoice.audio import windows_io as w; d = w.find_vb_cable(); data, sr = sf.read('cable-test.wav', dtype='float32'); sd.play(data, sr, device=d['output']['index']); sd.wait(); print('played into', d['output']['name'])"
Alternatively, play live with the output device selected:
aivoice --set "audio.output_device=CABLE Input (VB-Audio Virtual Cable)" say "windows cable test"
```

6. In Discord -> Settings -> Voice & Video, set Input Device to
   `CABLE Output (VB-Audio Virtual Cable)` and use "Let's Check" to confirm
   the test sentence is heard.

Record each result in the table. If a row fails, capture `aivoice support` and
open an issue with the Windows build, Python and driver versions.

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
