#!/usr/bin/env python3
"""Zero-shot voice cloning backend for AIVoice via OpenVoice V2.

Wire into AIVoice (config/default.yaml or --set):

    tts:
      backend: command
      voice_ref: voices/reference.wav        # ~10 s of the speaker to clone
      embedding_cache: voices/openvoice/se.pt
      lang: en-us
      command:
        - /path/to/aivoice/examples/cloner_openvoice2.py   # absolute path
        - --text
        - "{text}"
        - --out
        - "{out}"
        - --ref
        - "{ref}"
        - --cache
        - "{cache}"
        - --repo
        - /opt/OpenVoice

Setup (one time):

    1. Install the OpenVoice code (pip install -v git+https://github.com/myshell-ai/OpenVoice)
       plus requirements.txt from the same repo. Torch CPU is enough.
    2. Download the OpenVoice V2 checkpoint and its hparams JSON the same way
       the official demo_part3 notebook does, and point --ckpt / --config at them.
       (The repo tree does not ship the .pth files; they are distributed
       separately by myshell-ai.)
    3. Record a clean 10 s reference clip at any rate (mono preferred) and save
       it as `voices/reference.wav` under your AIVoice data root.

How it works per clause:
    base TTS (espeak-ng by default, override with --base-command, e.g. MeloTTS)
      -> OpenVoice V2 tone-color conversion into the reference speaker
      -> WAV at --out, which aivoice streams to the virtual microphone.

Notes for live use:
    * AIVoice runs this once per clause (subprocess), so the converter model
      is re-loaded each call (~1-3 s on CPU). That is why speakers are cached:
      the *target* embedding lands in {cache} and the *base* embedding next to
      it ({cache}.base.pt); both are skipped once present.
    * OpenVoice V2 adds an inaudible watermark by default; we disable it with
      the flag below. Re-enable with --watermark if you prefer.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

DEFAULT_BASE_COMMAND = ["espeak-ng", "--stdout"]
DEFAULT_TAU = 0.3


def log(msg: str) -> None:
    print(f"[cloner] {msg}", file=sys.stderr, flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--text", required=True, help="clause to synthesize ({text})")
    p.add_argument("--out", required=True, help="WAV path to write ({out})")
    p.add_argument("--ref", required=True, help="reference speaker clip ({ref})")
    p.add_argument("--cache", required=True,
                   help="path where the target speaker embedding is cached ({cache})")
    p.add_argument("--repo", required=True,
                   help="path to a myshell-ai/OpenVoice checkout (sys.path bootstrap)")
    p.add_argument("--config", required=True,
                   help="OpenVoice V2 hparams JSON (config/openvoice_v2/openvoice_v2_config.json)")
    p.add_argument("--ckpt", required=True,
                   help="tone_color_converter_v2.pth")
    p.add_argument("--base-command", default=None,
                   help="base TTS command as space-separated argv that writes a WAV to "
                        "stdout (default: espeak-ng). Point it at a MeloTTS/ChatTTS CLI "
                        "for better base quality.")
    p.add_argument("--base-voice", default="en-us",
                   help="espeak-ng voice when using the default base command")
    p.add_argument("--tau", type=float, default=DEFAULT_TAU,
                   help="tone-color strength, 0.0-1.0 (0.3 = subtle, 0.6 = strong)")
    p.add_argument("--device", default="auto", help="cpu | cuda:0 | auto (default auto)")
    p.add_argument("--watermark", action="store_true",
                   help="embed the OpenVoice inaudible watermark (off by default)")
    return p.parse_args()


def synthesize_base(base_command: list[str], base_voice: str, text: str, dest: Path) -> None:
    """Run the base TTS (WAV on stdout) and make sure we get real audio."""
    argv = [str(a) for a in base_command]
    if argv == list(DEFAULT_BASE_COMMAND):
        argv += ["-v", base_voice, "-s", "175"]  # aivoice ships espeak-ng
    try:
        proc = subprocess.run(argv + [text], capture_output=True, check=False, timeout=60)
    except FileNotFoundError as exc:
        raise SystemExit(f"cloner: base TTS not found: {argv[0]} ({exc})")
    except subprocess.SubprocessError as exc:
        raise SystemExit(f"cloner: base TTS failed: {exc}")
    if proc.returncode != 0 or not proc.stdout:
        raise SystemExit(f"cloner: base TTS exited {proc.returncode}: "
                         f"{proc.stderr.decode('utf-8', 'ignore')[:300]}")
    dest.write_bytes(proc.stdout)
    if dest.stat().st_size < 44:
        raise SystemExit("cloner: base TTS produced no audio")


def main() -> int:
    args = parse_args()

    if args.device == "auto":
        import torch
        args.device = "cuda:0" if torch.cuda.is_available() else "cpu"

    repo = Path(args.repo).expanduser().resolve()
    if not repo.is_dir():
        raise SystemExit(f"cloner: --repo not found: {repo}")
    sys.path.insert(0, str(repo))
    try:
        import torch
        from openvoice.api import ToneColorConverter
    except ImportError as exc:
        raise SystemExit(
            f"cloner: cannot import openvoice from {repo}: {exc}\n"
            "cloner: pip install -v git+https://github.com/myshell-ai/OpenVoice"
        ) from exc

    ref = Path(args.ref).expanduser()
    if not ref.exists():
        raise SystemExit(f"cloner: --ref not found: {ref} (record a ~10 s clip)")
    try:
        import soundfile as sf
        info = sf.info(str(ref))
        if info.duration < 2.0:
            log(f"warning: reference clip is only {info.duration:.1f}s; >= 10 s gives "
                "a more stable clone")
    except Exception as exc:  # noqa: BLE001 - sf.info is a convenience check only
        log.debug("reference clip check skipped: %s", exc)

    cache = Path(args.cache).expanduser()
    base_cache = cache.with_name(cache.name + ".base.pt")
    cache.parent.mkdir(parents=True, exist_ok=True)

    log(f"loading OpenVoice V2 converter on {args.device} ...")
    converter = ToneColorConverter(args.config, device=args.device,
                                   enable_watermark=bool(args.watermark))
    converter.load_ckpt(args.ckpt)

    # Target speaker: extract once, then reuse the cache forever.
    if cache.exists():
        log(f"target embedding cached at {cache.name} (reusing)")
        tgt_se = torch.load(cache, map_location=args.device)
    else:
        log("extracting target speaker embedding (first run only) ...")
        tgt_se = converter.extract_se([str(ref)], se_save_path=str(cache))

    with tempfile.TemporaryDirectory(prefix="aivoice-cloner-") as td:
        tmp = Path(td)
        base_wav = tmp / "base.wav"
        cmd = args.base_command.split() if args.base_command else list(DEFAULT_BASE_COMMAND)
        synthesize_base(cmd, args.base_voice, args.text, base_wav)

        src_se_path = tmp / "src_se.pt"
        # Source (base) speaker embedding: the timbre the converter pulls *from*.
        if base_cache.exists():
            src_se = torch.load(base_cache, map_location=args.device)
        else:
            src_se = converter.extract_se([str(base_wav)], se_save_path=str(src_se_path))
            shutil.move(str(src_se_path), str(base_cache))
            log(f"cached base speaker embedding at {base_cache.name} (first run only)")

        log("tone-color conversion ...")
        converter.convert(str(base_wav), src_se, tgt_se,
                          output_path=str(tmp / "converted.wav"), tau=args.tau)
        shutil.copyfile(str(tmp / "converted.wav"), args.out)

    if not Path(args.out).exists() or Path(args.out).stat().st_size < 44:
        raise SystemExit("cloner: produced no audio")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())