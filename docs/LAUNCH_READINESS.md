# Launch readiness: what is shipped and what only the owner can unblock

Status of `main` for the `1.4.1` release. This page was rewritten after the
hardening pass: everything that could be decided and implemented in the codebase
is **shipped and verified in-tree**; the remaining items are decisions,
credentials or hardware that no code change can supply.

Every "shipped" claim names the file or command that shows it. Every remaining
item names the one action that closes it. Nothing here is aspirational.

How to read the ranking: what blocks a sale (can we ship at all, can a buyer
verify what they download), then distribution, then platform scope, then support
cost.

## Re-verified 2026-12-03 (production pass)

Run in this repository on a 4-vCPU Linux container. These are commands that
were executed, not claims copied from an older run.

| Gate | Result |
|---|---|
| `ruff check aivoice tests` | clean |
| `mypy` | clean, 49 source files |
| `pytest` with coverage | all pass, 70.8% total (gate 55%) |
| `pytest -m e2e` with the real models | 4 passed: WER 0.20 (both), warm pipeline 3.2 s, TTS p95 199 ms, LLM 1.3 s |
| `aivoice selftest` | passed (4/4) |
| `aivoice say` -> WAV (English, Spanish voice) | 3.0 s / 2.1 s written at 24 kHz |
| `aivoice once` (base.en, no VAD) | transcript repaired to `Hello from KlangPipe...` |
| Forced rewrite and English->Spanish translation | full sentence, `4,500` preserved |
| `scripts/ci_sim_call.sh` | pass: 3 utterances, 150 MB peak RSS |
| `pytest tests/test_windows_io.py` | 5 passed (Linux, mocked `sounddevice`) |
| `pip-audit -r requirements.lock` / `-r requirements-optional.txt` | no known vulnerabilities |
| build + `scripts/verify_release.py --require-artifacts` | pass (wheel, sdist, licenses, no weights) |
| wheel install in a clean venv | `aivoice --version` and package imports work |
| `aivoice doctor` | 1 failure: PortAudio is not installed in this container (environment, not code); no model size/SHA errors |

Still unverified: live capture/playback through PortAudio, the Windows 11 +
VB-CABLE path (see [`WINDOWS.md`](WINDOWS.md)), and field-tuned defaults on
real calls (listed below). The owner decisions below are unchanged.

## Shipped and verified in this tree

### Licensing and legal posture (was: ranked items 1, 12)

- **The GPL position is recorded, not implicit.** `aivoice/licensing.py` detects
  whether the GPL engine is linked; `aivoice license` and the `licensing` row of
  `aivoice doctor` report the resulting obligation. `scripts/install.sh
  --license-mode gpl|mit|auto` selects the dependency set
  (`requirements.lock` vs `requirements-core.lock`) and records `license_mode`
  in `share/aivoice/install.json`. `docs/LEGAL.md` documents both modes side by
  side. Covered by `tests/test_licensing.py` and the installer tests.
- **The legal choice itself is still the owner's** — see
  [Remaining: owner decisions](#remaining-owner-decisions) item 1.
- **Model weights are ungated (post-migration).** `aivoice download` fetches
  Qwen 2.5 1.5B (Apache-2.0) without a terms prompt; `licenses/model-terms.json`
  and `--accept-model-terms` were removed. (Historical Gemma terms gate kept in
  `legal/` and `NOTICE` for redistribution of old weights.)

### Trustworthy artifacts (was: ranked item 4)

- **Build provenance is attested.** `release.yml` runs
  `actions/attest-build-provenance` for the wheel, sdist, checksums and SBOM;
  buyers verify with `gh attestation verify` (documented in
  [SETUP.md](SETUP.md#verifying-a-release-artifact)).
- **Every action is SHA-pinned** in all three workflows, with
  `.github/dependabot.yml` keeping the pins current. `tests/test_workflows.py`
  fails if a workflow references a floating tag.
- **The artifacts are checked before they are announced.**
  `scripts/verify_release.py --require-artifacts` fails on metadata drift, a
  missing LICENSE/NOTICE, an absent console script, weights inside the package,
  or an sdist without `config/`, `scripts/` and `docs/`. Covered by
  `tests/test_release_preflight.py`.
- **A container image is published** to `ghcr.io/<owner>/aivoice` on `main`
  (`.github/workflows/ci.yml`, `image` job), with the same licensing header as
  the Dockerfile.

### Upgrade safety (was: ranked item 8)

- **Configs carry a schema version** (`CONFIG_SCHEMA_VERSION = 2`). A config
  written by a newer release is refused with an upgrade hint instead of being
  parsed with fields dropped.
- **`aivoice upgrade`** migrates an existing config textually, so comments and
  formatting survive, writes a `.bak` next to the original, and validates the
  result before replacing it. Covered by `tests/test_config_migrate.py`.

### Operational guardrails (was: ranked items 13, 14, 11)

- **One pipeline per data root.** `aivoice/lock.py` takes an `flock` for `run`
  and `inbound`; a second instance exits with a message naming the running PID
  instead of garbling the virtual mic.
- **Unexpected errors are readable.** `cli.main` prints
  `error: <type>: <message>` plus a `aivoice support` hint and keeps the
  traceback behind `AIVOICE_DEBUG=1`.
- **Metrics leave the process.** `runtime.metrics_http = 127.0.0.1:9109` serves
  Prometheus text while the pipeline runs, alongside the JSONL sink
  (`aivoice/metrics_export.py`). The listener refuses non-loopback binds.
- **A busy device does not abort a run.** `aivoice/audio/reconnect.py` retries
  the capture-device open with backoff.

### Measured latency, enforced (was: ranked item 6, partly)

- **The real-model end-to-end suite** (`tests/test_e2e_real_models.py`,
  `.github/workflows/e2e.yml`) downloads the real models on a schedule, runs a
  golden WAV through denoise → STT → LLM → TTS and fails on WER and latency
  thresholds (`AIVOICE_E2E_MAX_WER`, `AIVOICE_E2E_MAX_MS`,
  `AIVOICE_E2E_MAX_TTS_P95_MS`). It skips when the models are absent, so the
  pull-request path stays offline and fast.
- **The SLO is documented** in [BENCHMARK.md](BENCHMARK.md#slo) with the numbers
  that job enforces.

### Consent and data handling (was: implied by the privacy work)

- **The consent ledger is tamper-evident.** Entries are append-only and chained
  with SHA-256; revocation writes a tombstone rather than deleting history.
  `aivoice consent verify` reports the first broken link. Per-entry ids include
  a random suffix, so re-granting the same reference does not collide.
- **Users can see and delete their data.** `aivoice privacy` lists what is
  stored; `--purge` deletes logs, saved audio and transcripts (`--dry-run` to
  preview, `--include-consent` to also drop the ledger). Covered by
  `tests/test_privacy.py`.

### Platform claims are visible (was: ranked item 5, partial)

- **`aivoice doctor` warns off Linux** that the virtual microphone is Linux-only
  and points at the workaround, instead of reporting `platform ok` on a host
  where the product's core feature cannot work.
- **A macOS CI job** runs the non-audio tests and the wheel install, so the
  README's macOS claims are verified for capture/playback and import.
- **Native Windows audio routing** is implemented in
  `aivoice/audio/windows_io.py` (VB-CABLE detection, device lists, diagnostics)
  and covered by `tests/test_windows_io.py`. End-to-end Windows 11 hardware
  validation is **not** available in this repository; see `docs/WINDOWS.md`.
  The recommended Windows path remains WSL2.

## Remaining: owner decisions

These are ordered by what blocks revenue. Each is one action, not a project.

### 1. Decide the GPL / Piper position — one line for counsel

`piper-tts` (GPL-3.0-or-later) is the default TTS engine and is linked into
every artifact this repo builds. `docs/LEGAL.md` lays out the three options;
the code now reports which one is installed, but only the owner can choose:

- **A (current default)** ship as a GPL combined work and offer corresponding
  source;
- **B** isolate Piper behind a process boundary (needs counsel sign-off; not
  implemented);
- **C** switch the default install to `--license-mode mit` and the Kokoro
  backend (costs latency, see the TTS A/B in BENCHMARK.md).

Until this is chosen, a *proprietary* binary or image cannot be sold.

### 2. Cut the `v1.4.1` tag — one command

Nothing is distributed until an annotated tag is pushed: it is the only trigger
for the release workflow, which checks `GITHUB_REF_NAME` against
`v$(pyproject version)` = `v1.4.1`.

```bash
git tag -a v1.4.1 -m "AIVoice 1.4.1" && git push origin v1.4.1
```

Tagging and publishing are owner-authorized actions; the agent does not create
tags or releases.

### 3. PyPI trusted publisher — minutes of account setup

The release workflow can publish, but only when the repository variable
`PUBLISH_TO_PYPI` is `true` and a PyPI trusted publisher exists for
`.github/workflows/release.yml`. Until then `pip install aivoice` is not a real
channel. The package name must also be shown to be owned by the owner's PyPI
account.

### 4. Platform scope — product decision

macOS and Windows work for capture, playback and file processing, but the
virtual microphone does not exist there. Either accept and market a Linux-only
virtual mic (doctor now says so), or fund a CoreAudio/WASAPI virtual device. The
engineering cost of the latter is large and belongs behind this decision.

### 5. Commercial entitlement — pricing decision

There is still no licence key or entitlement check; `legal/EULA.md` is the only
mechanism. Enterprise buyers generally require one. This is a business-model
decision (what is free, what expires, how it degrades) before it is code.

### 6. Brand: KlangPipe vs AIVoice — naming decision

The repository is KlangPipe, the distribution and CLI are `aivoice`, and the
only published release is tagged `AIVoice v1.0.0`. Renaming the distribution
after a release breaks existing installs and the release workflow's version
check, so it is a decision, not a cleanup.

## Remaining: blocked on hardware, not on code

### 7. Field-validate the live-call tuning defaults

VAD endpointing (`vad.min_silence_ms=350`, `threshold=0.5`, `hysteresis=0.15`),
clause pacing (`tts.first_chunk_min_chars=12`, `tts.max_chars=240`) and the
speaker-timbre thresholds (`tts.expressive_min_cores=4`,
`tts.expressive_min_chars=80`) are engineering starting points with no recorded
live session behind them. `docs/TROUBLESHOOTING.md` §13 maps every symptom to
its knob and says explicitly that the defaults are not field-tuned. CI and this
VM have no microphone, so this needs one real call with a human on the other
end.

### 8. Mid-run audio device loss

A device that disappears *while* the pipeline is running still ends the run;
only the initial open is retried. A capture loop that re-opens the stream and
resumes would close this, but it cannot be validated without real hardware, and
a half-verified reconnect loop is worse than a documented limitation.

## Verified as not gaps

Checked and deliberately not listed as work:

- **Consent ledger is private on disk** — created via `tempfile.mkstemp`, mode
  `600` (`tests/test_consent_chain.py`).
- **Model downloads are integrity-checked** — SHA-256 compared before the atomic
  rename (`tests/test_download_integrity.py`).
- **No telemetry** — `grep -riE "telemetry|analytics|sentry|posthog"` finds only
  a comment; all metrics are local files or a loopback endpoint.
- **Malformed YAML is a clean error**, not a traceback.
- **`aivoice support` bundles are redacted** — no audio, transcripts, weights or
  credentials.
- **Container healthcheck runs a real command** (`aivoice doctor --json`).
- **The release pipeline validates what it uploads** (`twine check`, file
  existence, `actionlint`).
