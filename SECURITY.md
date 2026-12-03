# Security policy

## Reporting a vulnerability

Do not open a public issue for a security problem.

Open a private report with GitHub's **Report a vulnerability** form:
https://github.com/Daniel-debug-boop/KlangPipe/security/advisories/new

Include:

* the affected version (`aivoice --version`),
* a description and, if possible, a minimal reproduction,
* the impact you believe it has.

You should get an acknowledgement within 3 business days and a remediation plan
within 10. Please give us a reasonable window to ship a fix before disclosing.

## Supported versions

| Version | Supported |
|---|---|
| 1.4.x | Yes |
| < 1.4 | No |

## Known dependency advisories

* **diskcache 5.6.3 (PYSEC-2026-2447 / CVE-2025-69872, medium).** Pulled in
  by the optional `llama-cpp-python` engine and used only by its `LlamaCache`.
  KlangPipe never constructs a `LlamaCache` and never passes a cache directory
  to llama.cpp, so the vulnerable pickle deserialization path is not reachable
  from this code. It is still installed with `.[llm]`; keep any cache
  directories out of attacker-writable locations until a fixed release exists
  (none published as of 2026-12-03). `pip-audit -r requirements.lock` and
  `pip-audit -r requirements-optional.txt` are clean; this advisory is only in
  the optional LLM engine's transitive dependency tree.

## Threat model

AIVoice runs locally and processes microphone audio. The relevant trust
boundaries:

* **Model downloads.** Every artifact, including configs, tokenizers and the
  optional Piper voices, is fetched over HTTPS and verified against a hard-coded
  size and SHA-256 in `aivoice/download.py` before the atomic rename. A mirror
  cannot substitute a file, and an upstream change fails loudly instead of being
  accepted. `aivoice doctor` re-verifies.
* **Language packs.** Packs are data, never code: only allow-listed config keys
  are applied. Remote packs must use HTTPS, paths are confined to the install
  directory, and `--sha256` pins the archive digest. Packs are **not**
  cryptographically signed; treat an unpinned remote pack as untrusted input.
* **TTS command backend.** `tts.command`, `tts.expressive_command` and
  `tts.expressive_worker_command` execute local programs with the user's
  privileges. They are empty by default and must never be populated from a
  downloaded pack or a remote config.
* **Container.** The image runs as UID 10001 (non-root) and writes only to
  `/data`. It needs `/dev/snd` and the host PulseAudio socket to serve live
  audio; that access is equivalent to microphone access, so do not run it with
  `--privileged`.

## What we do not do

No telemetry, no crash reporting, no analytics and no network calls during
inference. Model downloads are the only outbound traffic.
