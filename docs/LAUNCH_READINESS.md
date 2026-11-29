# Launch readiness: ranked follow-ups for a commercial release

Status as of the current `main` (release pipeline proven at `a89cf7d`, CI #7/#8 green). Every item below was checked
against this tree before it was written down; the evidence line names the file,
command or CI job that shows the gap. Items that turned out to be already
handled are listed under [Verified as not gaps](#verified-as-not-gaps) instead of
being carried as work. The version shipped by this tree is `1.2.0`.

How to read the ranking: cost of *not* doing it for a paying customer ranks
first (can we ship at all, is a distributed artifact trustworthy and current),
then revenue mechanics, then support cost, then hygiene.

## Shipped in this pass

Both were cheap, unambiguous and needed no owner decision, so they are done, not
listed as follow-ups:

- **Uninstall path** — `scripts/install.sh --uninstall` removes the launcher,
  manifest and private venv and leaves the data root alone. Covered by
  `tests/test_installer.py::test_uninstall_*` (3 tests).
- **Project identity is stated** — `README.md` now says the repository is
  KlangPipe while the product, distribution and CLI are AIVoice (`aivoice`).
  Renaming the distribution is left to the owner (item 16).
- **The live-call tuning surface is documented** — `docs/TROUBLESHOOTING.md` §13
  maps each rough edge (sentences cut off, choppy pacing, timbre-worker CPU
  spikes) to the exact config key and default, and states that the defaults are
  not field-tuned. Empirically validating them is item 7.
- **Filesystem errors no longer traceback** — `aivoice support` in an unwritable
  root used to die with a raw `PermissionError`. `aivoice/cli.py:main` now
  catches `OSError`, prints one error line plus a hint, and keeps the traceback
  behind `AIVOICE_DEBUG=1`. Covered by
  `tests/test_cli_surface.py::test_filesystem_error_is_a_clean_message_not_a_traceback`
  and `::test_debug_env_keeps_the_traceback_for_bug_reports`.

## Ranked follow-ups

### 1. Decide the GPL / Piper distribution position — owner decision

**What:** `piper-tts` is GPL-3.0-or-later and is both the default TTS engine and
a dependency of every artifact this repo builds, including the container image.

**Why it matters:** it determines whether you may ship a proprietary binary or
image at all, and what source you must offer. This is the only item that can
block a sale outright.

**Evidence:** `requirements.lock:20` → `piper-tts==1.8.0`; `Dockerfile` header
(`LICENSING: this image bundles piper-tts (GPL-3.0-or-later) ...`);
`docs/LEGAL.md` documents the obligation without choosing a position; the
`requirements-piper.txt` header states the same.

**Size:** decision, then packaging (see item 9). **Blocked on:** owner legal /
business position (options A/B/C are laid out in `docs/LEGAL.md`).

### 2. Publish to PyPI via a trusted publisher — owner configuration

**What:** the release workflow can publish, but only when the repository
variable `PUBLISH_TO_PYPI` is `true` and a PyPI trusted publisher exists for this
workflow.

**Why it matters:** `pip install aivoice` is the distribution channel buyers and
their security teams expect; today installation requires a git clone.

**Evidence:** `.github/workflows/release.yml` → `if: vars.PUBLISH_TO_PYPI ==
'true'`, `environment: pypi`, `permissions: id-token: write`, step
`pypa/gh-action-pypi-publish@release/v1`. The package name `aivoice` is not
verified as available/owned on PyPI (needs the owner's account).

**Size:** minutes of owner setup. **Blocked on:** owner (PyPI account + repo
variable).

### 3. Cut the `v1.2.0` tag — owner action

**What:** push an annotated tag; that is the only trigger for the release
besides the manual dispatch button.

**Why it matters:** nothing is distributed until this happens — no GitHub
release, no artifacts, no PyPI upload.

**Evidence:** `.github/workflows/release.yml` → `on: push: tags: ["v*"]`. The
tag-name/version check compares `GITHUB_REF_NAME` to
`v$(pyproject version)` = `v1.2.0`. Remote tags currently contain only the
pre-existing `v1.0.0`; the CI tooling available to the agent pushes branches, not
tags.

**Size:** one command. **Blocked on:** owner (or explicit authorization).

### 4. Sign artifacts and publish provenance — agent-actionable

**What:** Sigstore/cosign signatures (or `actions/attest-build-provenance`) for
the wheel, sdist, checksums and SBOM.

**Why it matters:** buyers and enterprise security reviews verify downloads;
SHA-256 checksums in the same release do not prove authorship if the release
account is compromised.

**Evidence:** `grep -riE "sigstore|cosign|gpg|sign" .github/workflows/*.yml`
returns nothing. The release publishes `SHA256SUMS` and `sbom.cdx.json` only
(`release.yml`, upload step).

**Size:** small (one workflow step + verification instructions in the README).
No owner decision needed; it needs the tag run to exercise end to end.

### 5. macOS / Windows virtual-microphone support, or an explicit Linux-only promise — owner scope + engineering

**What:** the virtual mic is created with PulseAudio/PipeWire tools, so the core
"appears as a microphone in Zoom/Discord" feature is Linux-only today.

**Why it matters:** this is the product's value proposition; half the addressable
buyers are on macOS or Windows, where the README points at WSL2 or a third-party
virtual device.

**Evidence:** `scripts/virtual_mic.sh:29` → `die "pactl not found..."`;
`aivoice/audio/io.py` discovers sinks/sources through `pactl`; `README.md`
platform caveats ("macOS ... needs a third-party virtual audio device", "On
Windows, use WSL2"); every CI job is `runs-on: ubuntu-latest`.

**Size:** large (CoreAudio / WASAPI virtual device, installer, CI runners).
**Blocked on:** owner product decision about target platforms.

### 6. Latency SLO with a CI regression gate — owner sets the budget

**What:** a documented target (for example p95 first-audio ≤ 2.5 s on the 2 vCPU
reference box) enforced by a benchmark job.

**Why it matters:** latency is the reason people would pay for a *real-time*
voice pipeline; without a gate, a dependency bump can silently make the product
unsellable.

**Evidence:** `aivoice bench` exists (`aivoice/cli.py:99,977`) and
`docs/BENCHMARK.md` records manual numbers, but `grep -rn "bench\|latency"
.github/workflows/*.yml` finds nothing: no job fails on a regression.

**Size:** medium (synthetic WAV fixture + threshold job). **Blocked on:** owner
choosing the acceptable budget.

### 7. Validate the live-call tuning defaults on a real call — blocked on hardware

**What:** VAD endpointing (`vad.min_silence_ms=350`, `threshold=0.5`,
`hysteresis=0.15`), clause pacing (`tts.first_chunk_min_chars=12`,
`tts.max_chars=240`) and the optional speaker-timbre worker thresholds
(`tts.expressive_min_cores=4`, `tts.expressive_min_chars=80`).

**Why it matters:** natural speech is where cut-off sentences, choppy pacing and
CPU spikes appear. These defaults decide whether a call feels usable, which is
the thing a buyer judges in the first five minutes.

**Evidence:** the values live in `aivoice/config.py` (`VadConfig`,
`InboundConfig`, `TtsConfig`) and are reachable with
`aivoice run --set vad.min_silence_ms=250` (all 11 keys verified to resolve).
There is no recorded session, benchmark or CI check that exercises them;
`docs/TROUBLESHOOTING.md` §13 now documents the surface and says explicitly that
the defaults are not field-tuned.

**Size:** small (one call plus a few threshold changes). **Blocked on:** real
audio hardware and the owner's time - CI and this VM have no microphone.

### 8. Upgrade path and config schema migration — agent-actionable

**What:** a version stamp in the config plus a migration step, and a documented
"upgrade" command (`aivoice upgrade` or a documented re-run of the installer).

**Why it matters:** every support ticket from a paying customer starts with "I
upgraded and my config broke". Re-running `scripts/install.sh` does refresh the
venv and package, but nothing migrates an existing YAML written by an older
schema.

**Evidence:** `grep -rn "schema_version\|config_version" aivoice/` returns
nothing; `aivoice --help` has no upgrade subcommand; `scripts/install.sh`
reinstalls `requirements.lock` and the project but performs no config migration.

**Size:** small-medium. No owner decision.

### 9. Commercial entitlement / licensing enforcement — owner business model

**What:** how a paid licence is expressed and checked (licence key, offline
entitlement file, or honour-system EULA), and what happens when it expires.

**Why it matters:** there is currently no mechanism to charge for the product
beyond the EULA; enterprise buyers usually require one.

**Evidence:** `legal/EULA.md` exists, but no licence-key or entitlement code —
no `license`, `entitlement`, `activation` handling in `aivoice/`. Nothing in the
CLI checks a licence.

**Size:** medium. **Blocked on:** owner pricing/business model (also item 6's
latency budget and the free/paid split).

### 10. Native packages: `.deb`, AppImage, Flatpak, Homebrew — owner channel choice

**What:** distribution beyond `scripts/install.sh`.

**Why it matters:** `bash scripts/install.sh` is a developer-grade install.
Desktop buyers expect a package manager entry; each channel also has review
requirements that surface licensing issues early.

**Evidence:** `scripts/` contains only `install.sh`, `install_system.sh`,
`release.sh`, `run.sh`, `virtual_mic.sh`; `docs/SETUP.md` states "There is **no
distro package, AppImage or Flatpak yet**".

**Size:** medium-large per channel. **Blocked on:** owner channel priority
(and item 1, since packaging redistributes Piper).

### 11. Metrics export for support and SLAs — agent-actionable

**What:** optional Prometheus/OpenTelemetry export alongside the existing JSONL
sink.

**Why it matters:** paying customers deploying this in a call centre need p95
per stage in their own dashboards; it also shortens support cycles.

**Evidence:** `aivoice/metrics.py` writes JSONL (`self._append_jsonl(...)`) and
keeps in-memory percentiles; `grep -n "prometheus\|otlp"` finds nothing.

**Size:** small-medium. No owner decision.

### 12. Model licence acceptance in the download flow — owner legal, small engineering

**What:** an explicit acceptance step (and recorded acknowledgment) for the Gemma
weights, which carry their own terms, before `aivoice download` fetches them.

**Why it matters:** redistribution/usage of the LLM weights is governed by the
Gemma Terms, not MIT; an enterprise buyer will ask who accepted them. Model
bytes are already integrity-checked, so this is purely a terms gate.

**Evidence:** `aivoice/download.py` verifies `sha256` (`_sha256`, compare at
lines ~139-197) but contains no terms/acceptance handling; `docs/LEGAL.md` notes
the Gemma obligations.

**Size:** small. **Blocked on:** owner legal wording.

### 13. Single-instance guard — agent-actionable

**What:** refuse (or coordinate) a second `aivoice run` against the same data
root.

**Why it matters:** two instances both publish to `AI_Virtual_Mic` and write the
same logs; the failure looks like "audio is garbled", which is a bad first
impression and a support cost.

**Evidence:** `grep -rn "flock\|fcntl\|lockfile\|pidfile" aivoice/ scripts/`
returns nothing.

**Size:** small. No owner decision.

### 14. Catch unexpected internal errors — agent-actionable

**What:** after this pass, `OSError` is friendly; other unexpected exceptions
still print a traceback.

**Why it matters:** a traceback in a paid desktop app reads as unfinished; a
single "internal error, run `aivoice support`" line with an opt-in traceback is
what users expect.

**Evidence:** `aivoice/cli.py:main` catches `AIVoiceError`, `KeyboardInterrupt`
and (new) `OSError` only.

**Size:** small. No owner decision.

### 15. CI platform matrix — agent-actionable

**What:** at least a macOS (and, if item 5 proceeds, Windows) runner executing
the non-audio tests and the wheel install.

**Why it matters:** the README makes macOS claims that no job verifies; a broken
wheel on macOS would be found by the customer.

**Evidence:** every job in `.github/workflows/ci.yml` and `release.yml` is
`runs-on: ubuntu-latest`.

**Size:** small (matrix entry; audio-dependent tests stay Linux-only).

### 16. Unify the KlangPipe / AIVoice naming — owner (brand)

**What:** the repository is `KlangPipe`, the product and CLI are `AIVoice` /
`aivoice`, and the only published release is tagged `AIVoice v1.0.0`.

**Why it matters:** search, PyPI listings and support pages show three names;
buyers and reviewers cannot tell whether KlangPipe and AIVoice are the same
product. Renaming the Python distribution after a release is disruptive, so it is
a decision, not a cleanup.

**Evidence:** repository URL `github.com/Daniel-debug-boop/KlangPipe` vs
`README.md:1` (`# AIVoice: ...`) and `pyproject.toml` `name = "aivoice"`; the
remote tag list contains only `v1.0.0`. `README.md` now carries an identity note
("repository is KlangPipe; product is AIVoice"), but no unification was chosen.

**Size:** small decision, medium execution (a distribution rename breaks
existing installs and the release workflow's version check). **Blocked on:**
owner brand decision.

## Verified as not gaps

Checked and deliberately **not** listed, because the code already handles them:

- **Consent ledger is private on disk** — created through `tempfile.mkstemp`
  (`aivoice/consent.py`) and observed as `600` on a real grant; the directory is
  `755` but contains only that file.
- **Container healthcheck is valid** — `Dockerfile` uses
  `HEALTHCHECK ... aivoice doctor --json`, and `aivoice doctor --json` really
  emits JSON (exit 0).
- **Model downloads are integrity-checked** — `aivoice/download.py` compares
  SHA-256 before and after the atomic rename; covered by
  `tests/test_download_integrity.py`.
- **No telemetry / phone-home** — `grep -riE "telemetry|analytics|sentry|
  posthog"` finds only a comment in `aivoice/metrics.py`; `docs/PRIVACY.md`
  matches the code. Metrics are local JSONL.
- **Malformed YAML is reported, not dumped as a traceback** —
  `aivoice config --config bad.yaml` prints `error: invalid YAML in <path>: ...`
  and exits 1.
- **Support surface** — `aivoice support` writes a redacted bundle (no audio,
  transcripts, weights or credentials) and `docs/TROUBLESHOOTING.md` exists.
- **Release pipeline mechanics** — sdist+wheel build, `twine check`, checksums,
  CycloneDX SBOM, upload-file existence and `actionlint` in CI were verified in
  the previous pass (commit `a89cf7d`).
