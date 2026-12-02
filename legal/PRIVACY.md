# Privacy policy (template)

> **Template, not legal advice.** Replace `[BRACKETED]` values and have counsel
> review it before publishing. The technical statements below are true of
> AIVoice 1.4.0 as shipped; keep them true or update this file.

**Last updated:** [DATE]
**Controller:** [COMPANY LEGAL NAME], [ADDRESS], [CONTACT EMAIL]

## What the software processes

* **Microphone audio** you select, captured in memory at 16 kHz.
* **Transcripts** of that audio, held in memory and printed to your terminal.
* **Technical metrics** such as stage timings, written to a local file
  (`logs/metrics.jsonl` by default). These contain no speech content.

## Where processing happens

On your device. Speech recognition, rewriting and synthesis run in local
processes; audio is not uploaded to us or to any third party.

## Network connections

The only outbound connections the Software makes are model downloads:

* `huggingface.co` (Whisper, Silero VAD, Piper voices, Gemma GGUF)
* `github.com` (optional Kokoro models)

These requests disclose your IP address and user agent to those hosts. No
account is required, and nothing about your audio is sent. Custom TTS command
backends you configure yourself are outside this policy.

## Retention

* Audio is discarded after each utterance unless you set `runtime.save_wav_dir`.
* Transcripts are printed, not stored, unless you redirect the terminal output.
* Metrics rotate with the log file you configure and contain timings only.
* `aivoice support` bundles exclude audio, transcripts, model weights and
  credentials; they include paths, device names and doctor results.
* `aivoice privacy` prints exactly what this install stores, and
  `aivoice privacy --purge` deletes the retained logs and saved audio
  (`--dry-run` previews it). The voice-cloning consent ledger is kept because
  deleting it is irreversible; `--include-consent` removes it too and states
  that cloning will need a new grant.

## Your responsibilities as a user

If you process another person's voice you are likely a controller of that data.
Obtain consent before capturing, retaining or sharing their speech, and disclose
synthetic speech where listeners could be misled.

## Your rights

Because we hold no personal data from your use of the Software, access, deletion
and portability requests are satisfied by deleting your local data directory
(`$AIVOICE_ROOT`, default `~/.aivoice`).

## Children

The Software is not directed at children under [16].
