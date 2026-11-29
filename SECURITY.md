# Security policy

## Reporting a vulnerability

Do not open a public issue for a security problem.

Email the maintainers at **security@example.com** (replace with the address you
monitor before publishing) with:

* the affected version (`aivoice --version`),
* a description and, if possible, a minimal reproduction,
* the impact you believe it has.

You should get an acknowledgement within 3 business days and a remediation plan
within 10. Please give us a reasonable window to ship a fix before disclosing.

## Supported versions

| Version | Supported |
|---|---|
| 1.1.x | Yes |
| < 1.1 | No |

## Threat model

AIVoice runs locally and processes microphone audio. The relevant trust
boundaries:

* **Model downloads.** All weights are fetched over HTTPS and verified against
  hard-coded SHA-256 digests in `aivoice/download.py`. A mirror cannot substitute
  a file. `aivoice doctor` re-verifies.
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
