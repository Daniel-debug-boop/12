# Changelog

All notable changes are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.2.0] - 2026-11-29

### Added

- **`scripts/install.sh`**: one-command Linux install. Detects `pactl`, a
  reachable audio server, `ffmpeg`, PortAudio and Python 3.10-3.13, prints the
  exact remediation for the local package manager instead of failing inside a
  traceback, installs the pinned runtime plus the `piper` extra into a private
  venv under `~/.local`, and writes the `aivoice` launcher. Supports `--check`,
  `--dry-run`, `--simulate`, `--prefix`, `--no-piper`.
- **`aivoice setup`**: first-run wizard that enumerates devices, prefers the
  virtual mic as the output target, synthesizes a real test phrase (rejecting
  silence), makes one real LLM call, validates the generated config and writes
  it atomically. Re-running is idempotent and preserves existing choices.
- **Headless mode**: `aivoice setup --simulate` uses a deterministic device
  probe and fake synthesis so the full first-run flow runs in CI and on machines
  with no microphone or PulseAudio.
- **Enforced consent gate** for the voice-cloning/reference-clip path
  (`aivoice/consent.py`): cloning backends refuse to load until a recorded
  acknowledgment exists for the exact reference audio and backend identity, and
  the synthetic-speech disclosure is emitted. `aivoice consent
  list|show|grant|revoke` manages the revocable ledger. Editing config cannot
  bypass it.
- `docs/SETUP.md`; CI jobs for the installer, the headless wizard and the
  consent gate.
- **Interactive paths are tested, not assumed**: `tests/test_interactive.py`
  drives `aivoice setup --simulate` and `aivoice consent grant` through a real
  pseudo-terminal (stdlib `pty`/`select`, no new dependency), covering typed
  answers, defaults, a second idempotent run, and negative/empty/EOF consent
  answers. The CI job that runs the consent gate prints the collected test IDs
  and fails if the selection is empty.

### Changed

- README quick start is now install -> `aivoice setup` -> run; the manual
  venv path is documented for contributors.
- The installer installs the pinned lock only. It no longer re-installs
  `requirements-piper.txt` afterwards, which could silently upgrade the TTS
  engine past the pinned version (`requirements-piper.txt` remains for manual
  and development installs).
- CI container job passes subcommands through the image entrypoint correctly
  (`--entrypoint` for plain binaries) and the release version check only
  applies to tag runs.
- Missing prerequisites now exit `2` on a plain install as well as with
  `--check`; before, the plain path exited `1` while the docs promised `2`.
- Ctrl-D (or Ctrl-C) at the `aivoice consent grant` prompt now refuses with
  `consent not recorded` and exit `1`; it used to raise `EOFError` and print a
  traceback.
- The README states the project identity: the repository is KlangPipe, the
  product and CLI are AIVoice (`aivoice`). Unifying the names is a separate
  decision.
- `docs/TROUBLESHOOTING.md` §13 documents the live-call tuning knobs (VAD
  endpointing, inbound endpointing, clause pacing, speaker-timbre worker
  thresholds) with their defaults and the symptom each one fixes.
- `scripts/install.sh --uninstall` removes the launcher, manifest and private
  venv, leaving the data root (config, models, consent records) untouched.
- Filesystem errors (permission denied, read-only data root) are reported as a
  one-line error with a hint instead of a traceback; `AIVOICE_DEBUG=1` restores
  the traceback for bug reports.
- The release workflow validates the artifacts it will publish (`twine check`),
  asserts every uploaded file exists, and scopes job permissions to what each
  job needs. The CI lint job now runs `actionlint` on every workflow file, so a
  broken workflow cannot land silently.

## [1.1.0] - 2026-11-29

Commercial-readiness release. No behavioural change to the audio pipeline.

### Added

- `LICENSE`, `NOTICE` and `THIRD_PARTY_LICENSES.md`, plus `docs/LEGAL.md`
  covering the GPL engine boundary, the Gemma flow-down obligations, voice
  licensing, consent and AI-disclosure duties.
- `legal/EULA.md` and `legal/PRIVACY.md` starting points.
- `SECURITY.md` with a threat model and disclosure process.
- `aivoice support` writes a redacted diagnostics bundle (no audio, no
  transcripts, no credentials) for support tickets.
- `aivoice packs install --sha256 HEX` pins a pack archive digest.
- Pinned runtime closure in `requirements.lock`; the container installs from it.
- CI now runs ruff, mypy, pytest with coverage, `pip-audit`, an artifact
  smoke-test and a container build; a tag-driven release workflow publishes
  checksums, an SBOM and (opt-in) PyPI artifacts.

### Changed

- **Default voice is now `en_US-joe-medium` (CC0)** instead of
  `en_US-lessac-medium`, whose training corpus is research-only and excludes
  commercial use of the resulting synthesis.
- `piper-tts` moved out of the core dependencies into the `piper` extra
  (`requirements-piper.txt`), so `pip install aivoice` stays permissively
  licensed. The default install therefore needs `aivoice[piper]` for Piper TTS.
- The container runs as an unprivileged user (UID 10001) with a healthcheck.
- `README` no longer describes language packs as "signed"; they are
  checksum-pinned and HTTPS-only.
- Language packs refuse `http://` URLs.

### Fixed

- Type errors across the pipeline, audio and CLI layers (mypy is now clean).
- Pack checksum and plain-HTTP handling; the cgroup CPU-quota parse no longer
  compares strings to ints.

## [1.0.0] - 2026-11-22

Initial release: denoise → STT → guard → LLM → TTS into a virtual microphone,
with push-to-talk, inbound translation, language packs, auto-profiles and
per-stage latency metrics.
