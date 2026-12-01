# Install and first run

Two commands take a normal Linux desktop from nothing to a working voice
pipeline:

```bash
bash scripts/install.sh     # detect prerequisites, install into ~/.local
bash scripts/install.sh --license-mode mit   # MIT-only: no GPL speech engine
aivoice setup               # devices + TTS/LLM checks, write the config
```

`aivoice run --profile fast_call` starts the pipeline afterwards.

If you also want the LLM rewrite stage, `scripts/install_system.sh` installs it
without the 5-20 minute source build: it reuses a wheel it built earlier, then
tries a prebuilt wheel from the official llama.cpp index, and only compiles as a
last resort (`--with-llm` guarantees the engine, `--llm-from-source` forces the
compile). `--prepack DIR` turns the result into an offline bundle for other
machines, and `--from-prepackage DIR` installs from one after verifying its
checksums. See
[the README](../README.md#llm-engine-no-20-minute-compile-and-an-offline-bundle).

> There is **no distro package, AppImage or Flatpak yet**. `scripts/install.sh`
> is the supported install path; a native package is future work. Nothing here
> requires root except installing missing system libraries, and the script tells
> you the exact command for your distribution instead of installing behind your
> back.

---

## 1. `scripts/install.sh`

What it does, in order:

1. **Detects prerequisites** — `pactl` (PulseAudio/PipeWire client), a reachable
   audio server, `ffmpeg`, PortAudio and Python 3.10–3.13.
2. **Stops before changing anything** if something is missing, printing the
   exact remediation for apt/dnf/pacman/zypper. Exit code `2`.
3. Creates a private virtualenv at `~/.local/lib/aivoice/venv` (no root).
4. Installs the pinned runtime closure from `requirements.lock`, which already
   includes the `piper` TTS engine at an exact version (no range re-install).
5. Installs AIVoice itself, then writes the launcher `~/.local/bin/aivoice`
   and a manifest at `~/.local/share/aivoice/install.json`.
6. Verifies the installed CLI runs and tells you if `~/.local/bin` is not on
   `PATH`.

Useful flags:

| Flag | Effect |
|---|---|
| `--check` | Report prerequisites only; exit `2` if anything is missing |
| `--dry-run` | Print the plan, create nothing |
| `--simulate` | Treat missing audio prerequisites as present (CI, headless) |
| `--prefix DIR` | Install under `DIR` instead of `~/.local` |
| `--no-piper` | Skip the GPL TTS engine (use Kokoro or `espeak` instead) |
| `--skip-system-deps` | Continue even though prerequisites are missing |
| `--skip-deps` | Skip the dependency install (reuse an existing venv) |
| `--uninstall` | Remove the launcher, manifest and venv; the data root is kept |
| `--license-mode gpl\|mit` | Link the GPL TTS engine (default) or install the MIT-only dependency set |

CI runs `--check --simulate`, a real install into a temporary prefix, and the
headless wizard on every push.

### Manual install (developers)

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -r requirements-piper.txt
pip install -e .
pip install -e '.[dev]'      # tests, ruff, mypy
```

---

## 2. `aivoice setup`

A real wizard, not a printout. Each step runs, is reported, and can fail with a
actionable remedy:

| Step (as printed by the wizard) | What it does |
|---|---|
| `pulse client (pactl)` / `audio server` / `ffmpeg` / `python audio backend` | system prerequisites |
| audio input | enumerates capture devices, prefers a physical mic over a monitor |
| audio output | enumerates playback devices, prefers `AI_Virtual_Mic` |
| device selection | applies the choice (or lets you pick interactively) |
| virtual microphone | verifies `AI_Virtual_Mic` + `AI_Clean_Microphone` exist |
| tts synthesis | synthesizes a real phrase and rejects silence (RMS threshold) |
| llm backend | one real rewrite call when `llm.enabled` |
| config written | validates the exact bytes, then writes atomically |

Properties that matter:

* **Nothing is written unless every required step passed.** The config is
  generated, parsed and validated before the atomic rename, so a failed run
  never leaves a half-written file and never clobbers a working config.
* **Re-running is safe.** Existing values are kept as the defaults, and the
  generated YAML is deterministic, so a second run produces identical bytes.
* **Interactive when you have a terminal**, defaults when you do not. Force the
  non-interactive path with `--non-interactive`.

Escape hatches: `--input-device`, `--output-device`, `--skip-tts`, `--skip-llm`,
`--root DIR` (write into a different data root), `--json` for machine-readable
output.

### Headless / simulated mode

`aivoice setup --simulate` swaps the device probe and the synthesis/LLM checks
for deterministic fakes. That is how the flow is covered in CI and how it can be
exercised on a box with no microphone and no audio server:

```bash
AIVOICE_ROOT=/tmp/first-run aivoice setup --simulate --non-interactive
AIVOICE_ROOT=/tmp/first-run aivoice config      # the config loads back
```

Simulated mode is for verification, not for producing a config you then use on
real hardware — run the wizard without `--simulate` for that.

---

## 3. Consent gate for voice cloning

The optional reference-clip path (`tts.expressive_worker_command`,
`tts.expressive_command`, or a `{ref}` placeholder in `tts.command`) is gated in
code. A config edit alone cannot enable it: the consent ledger is a separate
file, and the backend refuses to load without a record for that exact audio.

```bash
aivoice consent grant --reference voices/reference.wav \
    --backend expressive-worker:openvoice-runner --yes
aivoice consent list
aivoice consent show
aivoice consent revoke <record-id>
```

Without `--yes`, `grant` prints the acknowledgment and asks you to type `yes`.
Anything else - `no`, an empty line, or Ctrl-D - records nothing and exits `1`.
`--yes` is required in scripts, where there is no prompt to answer.

A record stores the reference SHA-256, the backend identity, the acknowledgment
text version and a UTC timestamp. Consent is bound to the **bytes** (swap the
file and it no longer applies) and to the **backend** (a new model needs a new
acknowledgment). Revoking takes effect on the next run.

When cloning is active, AIVoice emits the synthetic-speech disclosure the EULA
requires. Get the speaker's permission first; see [LEGAL.md](LEGAL.md).

---

## 4. Upgrading an existing install

Upgrading is two steps, in either order:

```bash
bash scripts/install.sh        # refresh the venv, package and launcher
aivoice upgrade                # migrate an older config to the current schema
```

The config carries a `schema_version`. Two things follow from that:

* a config written by an **older** release is migrated by `aivoice upgrade`, a
  textual edit that keeps your comments and formatting, validates the result
  and leaves a `.bak` beside the original (`--dry-run` shows the change first);
* a config written by a **newer** release is refused rather than half-read, so
  a downgrade fails loudly instead of silently dropping settings.

Re-running `aivoice setup` is always safe: existing values are kept as the
defaults and a second run produces identical bytes.

---

## Verifying a release artifact

A tagged release publishes the wheel, the sdist, `SHA256SUMS`, a CycloneDX
`sbom.cdx.json` and a Sigstore build provenance attestation for each of them.

```bash
sha256sum -c SHA256SUMS                                   # integrity
gh attestation verify dist/aivoice-*.whl --repo <owner>/<repo>   # provenance
```

The checksum proves the file matches the one listed; the attestation proves
*which workflow in which repository at which commit* produced it, which is what
a security review asks for when the release account itself could be compromised.

### Container image

`main` also builds the image and pushes it to the GitHub Container Registry on
every merge (tags `latest` and `sha-<short>`):

```bash
docker pull ghcr.io/<owner>/aivoice:latest
docker run --rm ghcr.io/<owner>/aivoice doctor --json
```

It is the same Dockerfile as a local build, so it carries the same licensing
header: the default image links `piper-tts` (GPL-3.0-or-later). Read
[LEGAL.md](LEGAL.md) before redistributing it.

---

## Troubleshooting

Run `aivoice doctor` first — it checks the environment, models, devices and
routing. For everything else see [TROUBLESHOOTING.md](TROUBLESHOOTING.md). If you
need to open an issue, `aivoice support` writes a redacted bundle (no audio, no
transcripts, no credentials).
