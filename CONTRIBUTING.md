# Contributing

## Setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,piper]"
pytest
```

On Debian/Ubuntu you also need `portaudio19-dev libsndfile1 ffmpeg`
(`sudo apt install ...`) for `sounddevice` and `soundfile` to import.

## Before opening a pull request

```bash
ruff check .
mypy
pytest --cov=aivoice
```

All three must pass. Coverage is enforced by `fail_under` in `pyproject.toml`;
add tests rather than lowering it.

## Ground rules

* **No new runtime dependency** without checking its license. The core
  dependency list must stay MIT/BSD/Apache; anything copyleft belongs in an
  optional extra and needs a note in `THIRD_PARTY_LICENSES.md`.
* **Never commit secrets, API keys, reference voice clips or recordings.**
* **Audio stays local.** Do not add telemetry or network calls to an inference
  path. Downloads must be HTTPS + SHA-256 pinned.
* **Do not weaken the glossary guard.** A rewrite that drops a masked price,
  name or time must remain rejected.
* Keep the fast path fast: check `aivoice bench` before/after changes that touch
  capture, VAD, STT or TTS.

## Commits

Conventional prefixes (`feat:`, `fix:`, `docs:`, `test:`, `chore:`) with a
one-line summary in the imperative mood.
