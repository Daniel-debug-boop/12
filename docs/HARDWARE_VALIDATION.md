# Hardware validation: procedure and record

Nothing in this repository can run a real sound card — CI and the development
container have no `/dev/snd`. This page is the procedure an owner runs on their
own machine, and the exact file the numbers go into. Until those numbers exist,
every claim about a live call stays a design target; `docs/AUDIO_RELIABILITY.md`
lists what is still untested.

`scripts/hardware_check.py` performs the Linux half and writes one JSON report.
It refuses to invent numbers: without PortAudio or a usable device it exits 3
with `status: not_run` and records nothing else.

## Linux: capture and the virtual microphone

One-time routing (PipeWire/PulseAudio; no root needed for the null sink):

```bash
pactl load-module module-null-sink sink_name=KlangPipeMic sink_properties=device.description=KlangPipeMic
```

Then point the output at it in `config/default.yaml`:

```yaml
audio:
  output_device: KlangPipeMic   # the virtual microphone other apps select
  input_device: null            # or the microphone name
```

### 1. Capture and level

```bash
python scripts/hardware_check.py --seconds 5 --json logs/hardware.json
```

Records, from what the device actually delivered:

| Field | Meaning |
|---|---|
| `captured_seconds` | seconds of audio received (not the time the script waited) |
| `blocks` | callback blocks, ~`seconds × 1000 / block_ms` |
| `dropout_gaps` / `dropout_seconds` | callback gaps longer than 2.5 blocks |
| `clipped_fraction` | share of samples at or above 0.99 |
| `peak` / `rms` | level of the captured signal |
| `silent` | true when the device sent nothing but zeros |

A silent device is the most common failure: the chosen input index is wrong or
the microphone is muted. `aivoice devices` lists the names.

### 2. Reconnect

The same run stops the stream and opens it again, timing the reopen
(`reopen_success`, `reopen_ms`). This is a close/open cycle, not an unplug:
for the unplug case, pull the USB device (or stop `pulseaudio`) during the
5-second capture and record whether the run ends without losing the session,
which is what `docs/AUDIO_RELIABILITY.md` describes as mid-session recovery.

### 3. Playback to the virtual microphone

The run synthesises “The quarterly review is scheduled for Tuesday at four
thirty.” with the configured engine and writes it to `audio.output_device`,
recording `played_seconds`, `write_ms` and `real_time_factor`. On the other
side, join a call with any app that lets you pick `KlangPipeMic` as its
microphone and confirm the sentence is audible and intelligible.

### 4. End-to-end latency (needs a loopback)

The virtual microphone must come back into an input for the script to hear its
own output:

```bash
pactl load-module module-loopback source=KlangPipeMic.monitor sink=<your speakers>
```

Then run the live pipeline (`aivoice run` or `aivoice inbound`) with
`audio.input_device` set to the monitor source and record, for ten turns:

* speech end → first synthesised audio audibly playing (`first_audio_ms`);
* speech end → last word of the reply (`turn_ms`);
* utterances split in two by the VAD (false endpoints);
* any turn where the audio was dropped, clipped or cut short.

`docs/SIMULATED_MIC.md` measures the same quantities without hardware (the
real VAD, queue and STT threads, a synthetic microphone); those numbers are
not a substitute for these.

## Windows

Kept separate until the Linux pass is complete, because the routing differs:
VB-CABLE replaces the null sink, and PortAudio follows the Windows default
device settings. The steps are in [`WINDOWS.md`](WINDOWS.md); record the same
fields in the same JSON shape, with `environment.platform` naming Windows.

## Where the numbers go

Write the report to `logs/hardware.json` (git-ignored) and copy the measured
table into [`AUDIO_RELIABILITY.md`](AUDIO_RELIABILITY.md) under “What still
needs real hardware”, replacing the row for the tested path. Keep the report
next to the numbers: a claim without a report cannot be reproduced, and a
report without a claim is not a verification.
