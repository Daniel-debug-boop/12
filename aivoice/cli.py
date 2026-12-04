"""Command line interface.

    aivoice run                 live pipeline (mic -> virtual mic)
    aivoice run --ptt           push-to-talk (socket / stdin / global key)
    aivoice inbound             translate the other person's voice to headphones
    aivoice once in.wav -o out.wav
    aivoice say "hello"         speak into the virtual mic
    aivoice transcribe in.wav
    aivoice bench               per-stage latency percentiles
    aivoice selftest            real TTS->STT->LLM->TTS round trip
    aivoice doctor              environment / model / audio health
    aivoice devices             list PortAudio devices
    aivoice route on|off|status manage the PulseAudio virtual mic
    aivoice profile             detect the active app / latency profile
    aivoice packs list|install|use|remove  language/accent packs
    aivoice download            fetch the models this config needs (2.0 GB on a mid-tier CPU)
    aivoice config              print effective configuration
    aivoice glossary            inspect the business glossary
    aivoice glossary suggest    mine saved transcripts for near-miss terms
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from . import __version__
from .config import PROJECT_ROOT, Config, dump_config, load_config
from .errors import AIVoiceError
from .logging_setup import setup_logging
from .metrics import Stats, benchmark


# --------------------------------------------------------------------------- #
# Parser
# --------------------------------------------------------------------------- #
def _common() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--config", metavar="FILE", help="extra YAML config (merged over defaults)")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="override any config key, e.g. --set tts.voice=am_michael")
    p.add_argument("--log-level", default=None, help="DEBUG|INFO|WARNING|ERROR")
    p.add_argument("--quiet", action="store_true", help="suppress non-error logs")
    return p


def build_parser() -> argparse.ArgumentParser:
    common = _common()
    p = argparse.ArgumentParser(
        prog="aivoice",
        description="Real-time denoise -> STT -> grammar -> TTS into a virtual microphone.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--version", action="version", version=f"aivoice {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", parents=[common], help="run the live pipeline")
    r.add_argument("--mode", choices=["assistant", "translate", "passthrough"])
    r.add_argument("--input-device", help="substring of the physical microphone name")
    r.add_argument("--output-device", help="substring of the virtual sink name")
    r.add_argument("--no-barge-in", action="store_true")
    r.add_argument("--save-wavs", action="store_true", help="keep per-utterance WAV/text files")
    r.add_argument("--ptt", action="store_true", help="push-to-talk instead of VAD auto-end")
    r.add_argument("--ptt-stdin", action="store_true", help="Enter starts, Enter stops")
    r.add_argument("--ptt-key", default=None, help="global key, e.g. space or f2 (needs pynput)")
    r.add_argument("--ptt-socket", default=None, help="Unix socket accepting down/up/toggle")
    r.add_argument(
        "--bypass-key",
        default=None,
        help="hold this global key to pass the raw mic through (needs pynput)",
    )
    r.add_argument(
        "--bypass-socket",
        default=None,
        help="Unix socket accepting down/up for the instant bypass",
    )
    r.add_argument("--auto-profile", action="store_true", help="switch profile from the active window")
    r.add_argument("--profile", default=None, help="force a latency profile")
    r.add_argument("--no-cue", action="store_true", help="disable the status line/toast")
    r.add_argument(
        "--backend",
        default=None,
        help="LLM backend: cuda|rocm|vulkan|metal|oci|cpu (auto-detected if not set)",
    )

    ib = sub.add_parser("inbound", parents=[common], help="translate the other person's voice")
    ib.add_argument("--input", default=None, help="monitor/source name (default: default sink monitor)")
    ib.add_argument("--output", default=None, help="headphone sink name (default: system output)")
    ib.add_argument("--to", default=None, help="target language (default: English)")
    ib.add_argument("--no-translate", action="store_true", help="transcribe/echo without translation")

    o = sub.add_parser("once", parents=[common], help="process a WAV file end to end")
    o.add_argument("input")
    o.add_argument("-o", "--output", default="out/once.wav")
    o.add_argument("--no-vad", action="store_true", help="treat the whole file as one utterance")
    o.add_argument("--language", default=None)
    o.add_argument(
        "--cloud",
        default=None,
        help="send the file to your own cloud relay (aivoice cloud-serve URL)",
    )

    s = sub.add_parser("say", parents=[common], help="speak text into the virtual mic")
    s.add_argument("text", nargs="+")
    s.add_argument("-o", "--output", default=None, help="write a WAV instead of playing")

    tr = sub.add_parser("transcribe", parents=[common], help="transcribe a WAV file")
    tr.add_argument("input")
    tr.add_argument("--language", default=None)

    b = sub.add_parser("bench", parents=[common], help="measure per-stage latency")
    b.add_argument("--audio", default=None, help="WAV to use; otherwise TTS generates one")
    b.add_argument("--repeat", type=int, default=5)
    b.add_argument("--json", default="logs/bench.json")
    b.add_argument("--skip-llm", action="store_true")

    st = sub.add_parser("selftest", parents=[common], help="end-to-end TTS->STT->LLM->TTS check")
    st.add_argument("--out", default="out/selftest")

    d = sub.add_parser("doctor", parents=[common], help="check environment, models and audio")
    d.add_argument("--json", action="store_true")
    d.add_argument(
        "--backend",
        default=None,
        help="force LLM backend (cuda|rocm|vulkan|metal|cpu); auto-detected if not set",
    )

    sub.add_parser("devices", parents=[common], help="list audio devices")

    rt = sub.add_parser("route", parents=[common], help="manage the virtual microphone")
    rt.add_argument("action", choices=["on", "off", "status", "default-on", "default-off",
                                       "service-install", "service-uninstall"])

    pr = sub.add_parser("profile", parents=[common], help="detect the active app / latency profile")
    pr.add_argument("--watch", action="store_true", help="keep watching the active window")
    pr.add_argument("--apply", metavar="NAME", default=None, help="apply a profile for this process")
    pr.add_argument("--json", action="store_true")

    pk = sub.add_parser("packs", parents=[common], help="language/accent packs")
    pk.add_argument("action", choices=["list", "install", "use", "remove", "show", "off"])
    pk.add_argument("value", nargs="?", default=None, help="pack id, or zip/URL for install")
    pk.add_argument("--force", action="store_true")
    pk.add_argument(
        "--sha256",
        default=None,
        metavar="HEX",
        help="expected SHA-256 of the pack archive (recommended for remote packs)",
    )

    ui = sub.add_parser("ui", parents=[common], help="launch the desktop UI")
    ui.set_defaults(func=cmd_ui)

    hw = sub.add_parser("hardware", parents=[common], help="detect hardware tier")
    hw.set_defaults(func=cmd_hardware)

    dl = sub.add_parser("download", parents=[common], help="download the models")
    dl.add_argument("--only", choices=["stt", "stt-extra", "vad", "llm", "tts", "tts-extra", "kokoro", "chatterbox"], default=None)
    dl.add_argument("--tier", default=None, choices=["entry_cpu", "mid_tier", "gpu_ultra"], help="hardware tier (auto-detected if omitted)")
    dl.add_argument("--force", action="store_true")
    dl.add_argument("--verify", action="store_true")

    sub.add_parser("config", parents=[common], help="print the effective configuration")
    g = sub.add_parser("glossary", parents=[common], help="inspect the glossary")
    g.add_argument("--text", default=None, help="test transcript repair on this text")
    gsub = g.add_subparsers(dest="glossary_command")
    gs = gsub.add_parser("suggest", help="mine saved transcripts for near-miss terms")
    gs.add_argument(
        "--from",
        dest="sources",
        action="append",
        default=None,
        metavar="PATH",
        help="file or directory to mine (repeatable; default: logs and saved transcripts)",
    )
    gs.add_argument(
        "--min-score",
        type=float,
        default=0.62,
        help="lowest similarity to report (default 0.62)",
    )
    gs.add_argument(
        "--min-count",
        type=int,
        default=2,
        help="minimum occurrences before a spelling is suggested (default 2)",
    )
    gs.add_argument("--limit", type=int, default=20, help="maximum candidates per kind")
    gs.add_argument(
        "--max-files",
        type=int,
        default=5000,
        metavar="N",
        help="stop after N files, so a huge tree stays bounded (default 5000)",
    )
    gs.add_argument(
        "--max-mb",
        type=float,
        default=256,
        metavar="MB",
        help="stop after reading MB megabytes across all files (default 256)",
    )
    gs.add_argument(
        "--no-new-terms",
        action="store_true",
        help="only report near-miss variants, not unknown repeated names",
    )
    gs.add_argument("--json", action="store_true", help="print candidates as JSON")

    sp = sub.add_parser(
        "support", parents=[common], help="write a redacted diagnostics bundle for support"
    )
    sp.add_argument("-o", "--output", default=None, help="output .zip path")

    pv = sub.add_parser(
        "privacy", parents=[common], help="show or delete the data this install stores"
    )
    pv.add_argument("--purge", action="store_true", help="delete logs, saved audio and transcripts")
    pv.add_argument(
        "--include-consent",
        action="store_true",
        help="also delete the voice-cloning consent ledger (not reversible)",
    )
    pv.add_argument("--dry-run", action="store_true", help="show what --purge would delete")
    pv.add_argument("--root", default=None, help="data root to inspect (default: the active one)")
    pv.add_argument("--json", action="store_true")

    up = sub.add_parser(
        "upgrade", parents=[common], help="migrate a config file to the current schema"
    )
    up.add_argument("--dry-run", action="store_true", help="report what would change")

    lic = sub.add_parser(
        "license", parents=[common], help="report the licence obligations of this install"
    )
    lic.add_argument("--json", action="store_true", help="machine-readable summary")

    su = sub.add_parser("setup", parents=[common], help="first-run setup wizard")
    cs = sub.add_parser(
        "cloud-serve",
        parents=[common],
        help="run the cloud relay: models here, thin clients forward turns",
    )
    cs.add_argument("--host", default="127.0.0.1")
    cs.add_argument("--port", type=int, default=8443)
    cs.add_argument("--token-file", default=None, help="shared bearer token file")
    cs.add_argument("--tls-cert", default=None, help="certificate for direct TLS")
    cs.add_argument("--tls-key", default=None)
    cs.add_argument("--profile", default=None, help="latency profile on the cloud")
    cs.add_argument(
        "--reference-voice",
        default=None,
        help="validated reference WAV advertised in /v1/capabilities (conditioning is not implemented)",
    )
    cs.add_argument("--mode", choices=["assistant", "translate"], default=None)
    su.add_argument(
        "--simulate",
        action="store_true",
        help="headless mode: simulated devices and synthesis (CI / no microphone)",
    )
    su.add_argument(
        "--non-interactive",
        action="store_true",
        help="accept the detected defaults without prompting",
    )
    su.add_argument("--input-device", default=None, help="microphone to capture from")
    su.add_argument("--output-device", default=None, help="virtual mic / output target")
    su.add_argument("--skip-tts", action="store_true", help="skip the synthesis check")
    su.add_argument("--skip-llm", action="store_true", help="skip the LLM check")
    su.add_argument("--root", default=None, help="data root to write the config into")
    su.add_argument("--json", action="store_true", help="machine-readable summary")

    cn = sub.add_parser(
        "consent", parents=[common], help="reference-clip consent ledger (voice cloning)"
    )
    cn.add_argument("action", choices=["list", "show", "grant", "revoke", "verify"])
    cn.add_argument("value", nargs="?", default=None, help="record id/digest for revoke")
    cn.add_argument("--reference", default=None, help="reference WAV the consent covers")
    cn.add_argument("--backend", default=None, help="cloning backend label")
    cn.add_argument("--note", default="", help="free-form note kept with the record")
    cn.add_argument("--ack-text-version", default=None, help="acknowledgment text version")
    cn.add_argument("--yes", action="store_true", help="record consent non-interactively")
    cn.add_argument("--root", default=None, help="data root holding the consent ledger")
    return p


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _cfg(args) -> Config:
    cfg = load_config(getattr(args, "config", None), overrides=getattr(args, "set", ()) or ())
    env_url = os.environ.get("AIVOICE_CLOUD_URL")
    if env_url and not cfg.cloud.url:
        cfg.cloud.url = env_url
    if getattr(args, "log_level", None):
        cfg.runtime.log_level = args.log_level.upper()
    setup_logging(cfg.runtime.log_level, quiet=getattr(args, "quiet", False))
    return cfg


def _fail(exc: AIVoiceError, code: int = 1) -> int:
    print(f"error: {exc}", file=sys.stderr)
    return code


def _version(pkg: str) -> str | None:
    try:
        return importlib.metadata.version(pkg)
    except importlib.metadata.PackageNotFoundError:
        return None


def _check(label: str, ok: bool, detail: str = "", *, warn: bool = False) -> tuple[str, str, str]:
    status = "ok" if ok else ("warn" if warn else "fail")
    return status, label, detail


def _platform_check() -> tuple[str, str, str]:
    """Report the host OS and whether the full product works on it.

    Capture and playback are cross-platform. The virtual microphone is a
    PulseAudio/PipeWire construct on Linux; on Windows 11 it is provided by
    VB-CABLE (see docs/WINDOWS.md). A host without a supported routing path
    gets a warning instead of a silent `ok`.
    """
    system = platform.system()
    detail = f"{system} {platform.machine()}, {os.cpu_count()} cpus"
    if system == "Linux":
        return _check("platform", True, detail)
    if system == "Windows":
        try:
            from .audio import windows_io

            diag = windows_io.diagnose()
            cable = diag.get("vb_cable")
            if cable:
                return _check(
                    "platform",
                    True,
                    f"{detail}; VB-CABLE detected ({windows_io.vb_cable_instructions()})",
                )
            return _check(
                "platform",
                False,
                f"{detail}; capture/playback work, but VB-CABLE is not installed "
                "(see docs/WINDOWS.md)",
                warn=True,
            )
        except Exception as exc:  # noqa: BLE001
            return _check("platform", False, f"{detail}; windows audio probe failed: {exc}", warn=True)
    return _check(
        "platform",
        False,
        f"{detail}; capture and playback work, but the virtual microphone is "
        "Linux-only (see docs/TROUBLESHOOTING.md#platforms)",
        warn=True,
    )


# --------------------------------------------------------------------------- #
# Commands
# --------------------------------------------------------------------------- #
def cmd_run(args) -> int:
    cfg = _cfg(args)
    if args.mode:
        cfg.runtime.mode = args.mode
    if args.input_device:
        cfg.audio.input_device = args.input_device
    if args.output_device:
        cfg.audio.output_device = args.output_device
    if args.no_barge_in:
        cfg.runtime.barge_in = False
    if args.save_wavs:
        cfg.runtime.save_wav_dir = "out/utterances"
    if args.ptt:
        cfg.runtime.ptt = True
    if args.ptt_stdin:
        cfg.runtime.ptt = True
        cfg.runtime.ptt_stdin = True
    if args.ptt_key:
        cfg.runtime.ptt = True
        cfg.runtime.ptt_key = args.ptt_key
    if args.ptt_socket:
        cfg.runtime.ptt = True
        cfg.runtime.ptt_socket = args.ptt_socket
    if args.bypass_key:
        cfg.runtime.bypass_key = args.bypass_key
    if args.bypass_socket:
        cfg.runtime.bypass_socket = args.bypass_socket
    if args.auto_profile:
        cfg.runtime.auto_profile = True
    if args.profile:
        from .autoprofile import apply_profile

        apply_profile(cfg, args.profile)
    if args.no_cue:
        cfg.runtime.status_cue = "none"
    if args.backend:
        # Explicit backend override; must be a valid backend name.
        if args.backend not in ("cuda", "rocm", "vulkan", "metal", "oci", "cpu"):
            print("error: --backend must be one of cuda, rocm, vulkan, metal, oci, cpu", file=sys.stderr)
            return 2
        cfg.llm.backend = args.backend
    cfg.validate()
    if args.cloud and cfg.runtime.mode == "passthrough":
        print("error: --cloud cannot be combined with passthrough", file=sys.stderr)
        return 2
    from .pipeline import Pipeline

    pipe = Pipeline(cfg, cloud=_cloud_client(args.cloud))
    exporter = None
    try:
        if cfg.runtime.metrics_http:
            from .metrics_export import MetricsServer

            exporter = MetricsServer(pipe.metrics, cfg.runtime.metrics_http).start()
            print(f"metrics: http://{exporter.address}/metrics", file=sys.stderr)
        pipe.start()
        pipe.run_forever()
    except AIVoiceError as exc:
        return _fail(exc)
    except KeyboardInterrupt:
        pass
    finally:
        pipe.stop()
        if exporter is not None:
            exporter.stop()
    return 0


def _cloud_client(url: str | None):
    if not url:
        return None
    from .cloud import CloudClient

    return CloudClient(url)


def cmd_cloud_serve(args) -> int:
    cfg = _cfg(args)
    if args.profile:
        from .autoprofile import apply_profile

        apply_profile(cfg, args.profile)
    if args.mode:
        cfg.runtime.mode = args.mode
    token = None
    if args.token_file:
        token = Path(args.token_file).read_text(encoding="utf-8").strip()
    else:
        token = os.environ.get("AIVOICE_CLOUD_TOKEN") or None
    from .cloud import CloudError, CloudServer, pipeline_handlers
    from .pipeline import Pipeline

    pipe = Pipeline(cfg)
    pipe.prepare()
    try:
        handlers = pipeline_handlers(pipe, reference_voice=args.reference_voice)
        server = CloudServer(
            handlers["turn"],
            host=args.host,
            port=args.port,
            token=token,
            tls_cert=args.tls_cert,
            tls_key=args.tls_key,
            stt_handler=handlers["stt"],
            llm_handler=handlers["llm"],
            tts_handler=handlers["tts"],
            capabilities=handlers["capabilities"],
        )
    except CloudError as exc:
        pipe.stop()
        return _fail(exc)
    except OSError as exc:
        pipe.stop()
        return _fail(CloudError(f"cannot bind {args.host}:{args.port}: {exc}"))
    print(
        f"cloud relay on {server.url}  token={'set' if token else 'off (loopback only)'}",
        file=sys.stderr,
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.close()
        pipe.stop()
    return 0


def cmd_once(args) -> int:
    cfg = _cfg(args)
    from .pipeline import Pipeline

    pipe = Pipeline(cfg, cloud=_cloud_client(args.cloud))
    try:
        result = pipe.process_file(args.input, args.output, use_vad=not args.no_vad,
                                   language=args.language)
    except AIVoiceError as exc:
        return _fail(exc)
    print(json.dumps(result.__dict__, indent=2, ensure_ascii=False))
    print(f"\nwrote {result.output_wav}")
    return 0


def cmd_say(args) -> int:
    cfg = _cfg(args)
    from .pipeline import Pipeline

    try:
        Pipeline(cfg).say(" ".join(args.text), output_wav=args.output)
    except AIVoiceError as exc:
        return _fail(exc)
    return 0


def cmd_inbound(args) -> int:
    cfg = _cfg(args)
    cfg.inbound.enabled = True
    if args.input:
        cfg.inbound.input_device = args.input
    if args.output:
        cfg.inbound.output_device = args.output
    if args.to:
        cfg.inbound.target_language = args.to
    if args.no_translate:
        cfg.inbound.translate = False
    cfg.validate()
    from .inbound import InboundPipeline

    pipe = InboundPipeline(cfg)
    try:
        pipe.start()
        pipe.run_forever()
    except AIVoiceError as exc:
        pipe.stop()
        return _fail(exc)
    except KeyboardInterrupt:
        pipe.stop()
    return 0


def cmd_profile(args) -> int:
    cfg = _cfg(args)
    from .autoprofile import PROFILES, apply_profile, classify, detect_active_window

    if args.apply:
        applied = apply_profile(cfg, args.apply)
        print(f"profile -> {args.apply}: {applied or 'no overrides'}")
        return 0
    window = detect_active_window()
    name = classify(window)
    if args.json:
        print(json.dumps({
            "window": {"app": window.app, "title": window.title} if window else None,
            "profile": name,
            "settings": PROFILES[name],
            "available": sorted(PROFILES),
        }, indent=2))
        return 0
    print(f"active window: {window.app if window else '(undetected)'}")
    if window and window.title:
        print(f"title:         {window.title}")
    print(f"profile:       {name}")
    for k, v in (PROFILES[name] or {}).items():
        print(f"  {k} = {v}")
    if args.watch:
        from .autoprofile import ProfileWatcher

        print("\nwatching (Ctrl-C to stop)...")
        watcher = ProfileWatcher(
            cfg, interval=cfg.runtime.profile_interval_s,
            on_change=lambda n, w, a: print(f"-> {n} ({w or 'no window'}) {a or ''}", flush=True),
        ).start()
        try:
            while True:
                time.sleep(0.5)
        except KeyboardInterrupt:
            watcher.stop()
    return 0


def cmd_packs(args) -> int:
    cfg = _cfg(args)
    from .packs import activate, active_id, deactivate, install, list_packs, load, remove

    root = cfg.resolve(cfg.packs.dir)
    action = args.action
    if action == "list":
        packs = list_packs(root)
        active = active_id(root)
        if not packs:
            print(f"no packs in {root}")
            print("install one: aivoice packs install ./my-pack.zip")
            return 0
        for p in packs:
            mark = "*" if p.id == active else " "
            print(f"{mark} {p.id:<16} {p.version:<8} {p.name}")
        return 0
    if action == "install":
        if not args.value:
            print("error: packs install needs a .zip path or URL", file=sys.stderr)
            return 2
        p = install(args.value, root, force=args.force, sha256=args.sha256)
        print(f"installed {p.id} ({p.name}) -> {p.root}")
        print(f"activate it: aivoice packs use {p.id}")
        return 0
    if action == "use":
        if not args.value:
            print("error: packs use needs a pack id", file=sys.stderr)
            return 2
        activate(root, args.value)
        p = load(root, args.value)
        print(f"active pack: {p.id} ({p.name})")
        print("applies to every new aivoice process; restart `aivoice run` if it is running")
        return 0
    if action == "remove":
        if not args.value:
            print("error: packs remove needs a pack id", file=sys.stderr)
            return 2
        remove(root, args.value)
        print(f"removed {args.value}")
        return 0
    if action == "off":
        deactivate(root)
        print("no active pack")
        return 0
    if action == "show":
        if not args.value:
            print("error: packs show needs a pack id", file=sys.stderr)
            return 2
        p = load(root, args.value)
        print(json.dumps({"id": p.id, "name": p.name, "version": p.version,
                          "root": str(p.root), **p.meta}, indent=2, ensure_ascii=False))
        return 0
    return 2


def cmd_transcribe(args) -> int:
    cfg = _cfg(args)
    from .stages.stt import Transcriber

    tr = Transcriber(cfg.stt)
    try:
        tr.load()
        tr.warmup()
        out = tr.transcribe_file(args.input, sample_rate=cfg.audio.capture_rate,
                                 language=args.language)
    except AIVoiceError as exc:
        return _fail(exc)
    print(json.dumps(out.__dict__, indent=2, ensure_ascii=False))
    return 0


def cmd_devices(args) -> int:
    from .audio.io import list_devices, pactl_sinks, pactl_sources

    try:
        print(list_devices())
    except AIVoiceError as exc:
        print(exc, file=sys.stderr)
    except Exception as exc:  # noqa: BLE001 - PortAudio raises its own error types
        # No sound server / no PortAudio build is a normal laptop state; report
        # it instead of crashing with a traceback.
        print(f"error: cannot query audio devices: {exc}", file=sys.stderr)
    sinks, sources = pactl_sinks(), pactl_sources()
    if sinks or sources:
        print("\npulse sinks:   " + (", ".join(sinks) or "-"))
        print("pulse sources: " + (", ".join(sources) or "-"))
    # On Windows there is no PulseAudio; report VB-CABLE status instead.
    if sys.platform.startswith("win"):
        try:
            from .audio import windows_io

            print("\n" + windows_io.vb_cable_instructions())
            cable = windows_io.find_vb_cable()
            if cable is not None:
                print("input devices : " + ", ".join(d["name"] for d in windows_io.list_input_devices()))
                print("output devices: " + ", ".join(d["name"] for d in windows_io.list_output_devices()))
        except Exception as exc:  # noqa: BLE001
            print(f"windows audio probe failed: {exc}", file=sys.stderr)
    return 0


def cmd_route(args) -> int:
    if sys.platform.startswith("win"):
        # There is no PulseAudio virtual mic on Windows; routing goes through
        # VB-CABLE. Report status instead of invoking the Linux helper.
        try:
            from .audio import windows_io

            print(windows_io.vb_cable_instructions())
            print("\nOn Windows, select 'CABLE Output (VB-Audio Virtual Cable)' as the")
            print("microphone in Discord/Zoom/Teams and run `aivoice run` with")
            print("audio.output_device set to the VB-CABLE input.")
        except Exception as exc:  # noqa: BLE001
            print(f"error: windows audio probe failed: {exc}", file=sys.stderr)
            return 1
        return 0
    script = PROJECT_ROOT / "scripts" / "virtual_mic.sh"
    if not script.exists():
        print(f"error: {script} not found", file=sys.stderr)
        return 1
    proc = subprocess.run(["bash", str(script), args.action], check=False)
    return proc.returncode


def cmd_download(args) -> int:
    from .download import download_all, required_groups

    try:
        download_all(
            only=args.only,
            force=args.force,
            verify=args.verify,
            tier=getattr(args, "tier", None),
            # --only is an explicit override for one group; a bare download
            # installs exactly what this config needs (`--config`, `--set`).
            groups=None if args.only is not None else required_groups(_cfg(args)),
        )
    except AIVoiceError as exc:
        return _fail(exc)
    return 0


def cmd_config(args) -> int:
    cfg = _cfg(args)
    print(dump_config(cfg), end="")
    return 0


def cmd_privacy(args) -> int:
    """Inventory the data the product stores, and optionally delete it."""
    from .privacy import inventory, purge, report

    root = args.root
    if not args.purge:
        if args.json:
            print(
                json.dumps(
                    [
                        {
                            "name": e.name,
                            "path": str(e.path),
                            "files": e.files,
                            "bytes": e.bytes,
                            "removable": e.removable,
                            "description": e.description,
                        }
                        for e in inventory(root)
                    ],
                    indent=2,
                )
            )
        else:
            print(report(root))
            print("\nnext: `aivoice privacy --purge` deletes the removable directories")
        return 0

    removed = purge(root, include_consent=args.include_consent, dry_run=args.dry_run)
    if not removed:
        print("nothing to delete")
        return 0
    verb = "would delete" if args.dry_run else "deleted"
    for entry in removed:
        print(f"{verb} {entry.name}/ ({entry.files} files, {entry.human_size()})")
    if args.include_consent:
        print("note: the consent ledger was removed; voice cloning now requires a new grant")
    return 0


def cmd_upgrade(args) -> int:
    """Migrate an existing config file; the package is refreshed by the installer."""
    from .config import DEFAULT_CONFIG_PATH
    from .config_migrate import migrate_file

    target = args.config or DEFAULT_CONFIG_PATH
    try:
        result = migrate_file(target, dry_run=args.dry_run)
    except AIVoiceError as exc:
        return _fail(exc)
    print(result.describe())
    print("the package itself is upgraded by re-running: bash scripts/install.sh")
    return 0


def cmd_license(args) -> int:
    """Report which licence obligations the installed dependency set carries."""
    from .licensing import describe, detect

    position = detect()
    if args.json:
        print(json.dumps(position.as_dict(), indent=2))
    else:
        print(describe(position))
    return 0


def cmd_setup(args) -> int:
    cfg = _cfg(args)
    from .setup_wizard import run_setup

    interactive = not args.non_interactive and sys.stdin.isatty()
    result = run_setup(
        cfg,
        simulate=args.simulate,
        non_interactive=not interactive,
        input_device=args.input_device,
        output_device=args.output_device,
        skip_tts=args.skip_tts,
        skip_llm=args.skip_llm,
        root=args.root,
    )
    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
    else:
        for step in result.steps:
            mark = "[ ok ]" if step.ok else ("[skip]" if step.skipped else "[FAIL]")
            print(f"{mark} {step.name:<22}  {step.detail}")
            if step.remedy and not step.acceptable:
                print(f"       next: {step.remedy}")
        if result.written:
            print(f"\nwrote {result.config_path}")
            print(f"state  {result.state_path}")
            print("next: `aivoice doctor`, then `aivoice run --profile fast_call`")
        else:
            print("\nsetup incomplete; the configuration was not written")
    return 0 if (result.ok and result.written) else 1


def cmd_consent(args) -> int:
    from . import consent

    root = args.root
    action = args.action
    try:
        if action == "list":
            records = consent.load_records(root)
            if not records:
                print("no consent records")
                return 0
            for rec in records:
                print(f"{rec.id:<16} {rec.backend:<28} {rec.acknowledged_at}  {rec.reference}")
            return 0
        if action == "verify":
            entries = consent.load_entries(root)
            if entries and not any(entry.entry_hash for entry in entries):
                print(
                    f"ledger is unchained (written before consent version "
                    f"{consent.CONSENT_VERSION}); it is re-chained on the next grant"
                )
                return 0
            ok, detail = consent.verify_chain(entries)
            if ok:
                print(f"consent ledger ok: {detail}")
                return 0
            print(f"error: {detail}", file=sys.stderr)
            return 1
        if action == "show":
            print(
                json.dumps(
                    {
                        "ack_text_version": consent.ACK_TEXT_VERSION,
                        "ack_text": consent.ACK_TEXT,
                        "disclosure": consent.DISCLOSURE,
                        "records": [r.to_dict() for r in consent.load_records(root)],
                        "entries": [r.to_dict() for r in consent.load_entries(root)],
                    },
                    indent=2,
                )
            )
            return 0
        if action == "grant":
            if not args.reference:
                print("error: consent grant needs --reference FILE", file=sys.stderr)
                return 2
            backend = args.backend or consent.cloning_backend(_cfg(args).tts)
            if not backend:
                print(
                    "error: no cloning backend is configured; pass --backend to name it",
                    file=sys.stderr,
                )
                return 2
            if not args.yes:
                if not sys.stdin.isatty():
                    print(
                        "refusing to record consent non-interactively without --yes",
                        file=sys.stderr,
                    )
                    return 2
                print(consent.ACK_TEXT)
                try:
                    answer = input("Type 'yes' to record this consent: ").strip().lower()
                except (EOFError, KeyboardInterrupt):
                    # Ctrl-D / Ctrl-C must refuse, never traceback or hang.
                    print("\nconsent not recorded (no acknowledgment given)")
                    return 1
                if answer != "yes":
                    print("consent not recorded")
                    return 1
            rec = consent.grant(
                args.reference,
                backend=backend,
                note=args.note,
                ack_text_version=args.ack_text_version or consent.ACK_TEXT_VERSION,
                root=root,
            )
            print(f"recorded consent {rec.id} for {rec.reference} ({rec.backend})")
            consent.emit_disclosure(sys.stdout)
            return 0
        if action == "revoke":
            if not args.value:
                print("error: consent revoke needs a record id or digest", file=sys.stderr)
                return 2
            removed = consent.revoke(args.value, root)
            print(f"revoked {removed} consent record(s)")
            return 0 if removed else 1
    except AIVoiceError as exc:
        return _fail(exc)
    return 2


def cmd_support(args) -> int:
    cfg = _cfg(args)
    from .support import write_bundle

    path = write_bundle(cfg, Path(args.output) if args.output else None)
    print(f"wrote {path}")
    print("the bundle contains no audio, transcripts, model weights or credentials")
    return 0


def _bytes_label(count: int) -> str:
    if count >= 1_000_000:
        return f"{count / 1_000_000:.1f} MB"
    if count >= 1_000:
        return f"{count / 1_000:.0f} kB"
    return f"{count} B"


def _cmd_glossary_suggest(args, cfg, glossary, glossary_path) -> int:
    from .text.suggest import find_candidates, gather_texts

    max_files = getattr(args, "max_files", 5000)
    max_mb = getattr(args, "max_mb", 256.0)
    if max_files < 1:
        print("error: --max-files must be at least 1", file=sys.stderr)
        return 2
    if max_mb <= 0:
        print("error: --max-mb must be greater than 0", file=sys.stderr)
        return 2

    sources = list(getattr(args, "sources", None) or [])
    if not sources:
        if cfg.runtime.save_wav_dir:
            sources.append(str(cfg.resolve(cfg.runtime.save_wav_dir)))
        sources.append(str(cfg.resolve("logs")))
    report = gather_texts(
        sources,
        max_files=max_files,
        max_total_bytes=int(max_mb * 1_000_000),
    )
    for note in report.notes:
        print(f"note: {note}", file=sys.stderr)
    if not report.texts:
        print(
            "no transcripts found; pass --from a log, a saved transcript or a directory",
            file=sys.stderr,
        )
        return 1

    variants, new_terms, stats = find_candidates(
        report.texts,
        glossary,
        min_score=args.min_score,
        min_count=args.min_count,
        limit=args.limit,
        include_new_terms=not getattr(args, "no_new_terms", False),
    )
    found = [*variants, *new_terms]
    if args.json:
        print(json.dumps([c.as_dict() for c in found], indent=2))
        return 0

    elapsed = (
        f"{stats.elapsed_ms / 1000:.1f} s"
        if stats.elapsed_ms >= 1000
        else f"{stats.elapsed_ms:.0f} ms"
    )
    print(
        f"scanned {report.files_scanned} file(s) · {_bytes_label(report.bytes_read)} · "
        f"{len(report.texts)} transcript(s) · skipped {report.files_skipped} · "
        f"{stats.windows:,} windows scored "
        f"({stats.prefiltered:,} filler windows skipped) in {elapsed}"
    )
    if not found:
        print(
            f"no near misses between {args.min_score:.2f} and the "
            f"{glossary.fuzzy_threshold:.2f} auto-correct threshold, and no "
            "repeated unknown names"
        )
        print("try --min-count 1 or --min-score 0.55 for more candidates")
        return 0

    print()
    print(
        f"  {'kind':<9} {'canonical':<20} {'spelling':<20} {'score':>5}  {'seen':>4}  source"
    )
    for c in found:
        where = Path(c.sources[0]).name if c.sources else "?"
        if len(c.sources) > 1:
            where = f"{where} (+{len(c.sources) - 1})"
        score = "—" if c.score is None else f"{c.score:.2f}"
        kind = "variant" if c.kind == "variant" else "new term"
        print(
            f"  {kind:<9} {c.canonical:<20} {c.observed:<20} {score:>5}  "
            f"{c.count:>4}  {where}"
        )
    print()
    if variants:
        first = variants[0]
        print(f"add a variant in {glossary_path}:")
        print(
            "  "
            + json.dumps(
                {"canonical": first.canonical, "variants": [first.observed]},
                ensure_ascii=False,
            )
        )
    if new_terms:
        first_term = new_terms[0]
        print(f"add a new term in {glossary_path}:")
        print(
            "  "
            + json.dumps({"canonical": first_term.canonical}, ensure_ascii=False)
        )
    return 0


def cmd_glossary(args) -> int:
    cfg = _cfg(args)
    from .text.glossary import Glossary

    glossary_path = cfg.resolve(cfg.llm.glossary_path)
    g = Glossary.load(glossary_path)
    if getattr(args, "glossary_command", None) == "suggest":
        return _cmd_glossary_suggest(args, cfg, g, glossary_path)
    print(f"glossary: {len(g)} terms, {len(g.protected_patterns)} protected patterns")
    for term in g.terms:
        extra = f"  (variants: {', '.join(term.variants)})" if term.variants else ""
        print(f"  - {term.canonical}{extra}")
    if args.text:
        corrected, fixes = g.correct_transcript(args.text)
        masked = g.protect(corrected)
        print(f"\nin:        {args.text}")
        print(f"corrected: {corrected}")
        print(f"masked:    {masked.text}")
        for f in fixes:
            print(f"  fix: {f.original!r} -> {f.corrected!r} (score {f.score:.2f})")
    return 0


# --------------------------------------------------------------------------- #
# Doctor
# --------------------------------------------------------------------------- #
def _matching_device(query: str | None, choices: list[str]) -> str | None:
    if not query:
        return None
    needle = query.strip().lower()
    return next(
        (name for name in choices if needle == name.lower() or needle in name.lower() or name.lower() in needle),
        None,
    )


def _routing_checks(
    cfg: Config,
    *,
    sinks: list[str],
    sources: list[str],
    input_devices: list[str],
    output_devices: list[str],
    default_sink: str | None,
    default_input: str | None,
) -> list[tuple[str, str, str]]:
    rows: list[tuple[str, str, str]] = []
    audio_input = cfg.audio.input_device or default_input
    if audio_input and (
        "ai_clean_mic" in audio_input.lower()
        or "ai_virtual_mic" in audio_input.lower()
        or "monitor" in audio_input.lower()
    ):
        rows.append(
            _check(
                "assistant input routing",
                False,
                f"{audio_input!r} looks like a monitor/virtual output; select a physical microphone to avoid loops",
                warn=True,
            )
        )
    if cfg.audio.input_device and not _matching_device(
        cfg.audio.input_device, input_devices + sources
    ):
        rows.append(
            _check(
                "configured microphone",
                False,
                f"{cfg.audio.input_device!r} did not match an available input; run `aivoice devices` and choose a listed microphone",
                warn=True,
            )
        )
    if cfg.audio.output_device and not _matching_device(
        cfg.audio.output_device, output_devices + sinks
    ):
        rows.append(
            _check(
                "configured virtual mic",
                False,
                f"{cfg.audio.output_device!r} did not match an available output; run `aivoice devices` or `aivoice route on`",
                warn=True,
            )
        )

    if cfg.inbound.enabled:
        source_query = cfg.inbound.input_device
        if source_query is None and default_sink:
            source_query = f"{default_sink}.monitor"
        source = _matching_device(source_query, sources) or source_query
        output_query = cfg.inbound.output_device or default_sink
        output = _matching_device(output_query, sinks + output_devices) or output_query
        if cfg.inbound.input_device and not _matching_device(
            cfg.inbound.input_device, input_devices + sources
        ):
            rows.append(
                _check(
                    "inbound input routing",
                    False,
                    f"{cfg.inbound.input_device!r} did not match an available input/monitor; run `aivoice devices`",
                    warn=True,
                )
            )
        if cfg.inbound.output_device and not _matching_device(
            cfg.inbound.output_device, output_devices + sinks
        ):
            rows.append(
                _check(
                    "inbound output routing",
                    False,
                    f"{cfg.inbound.output_device!r} did not match an available output; run `aivoice devices`",
                    warn=True,
                )
            )

        if source and source.lower().endswith(".monitor"):
            monitored_sink = source[: -len(".monitor")]
            if output and (
                monitored_sink.lower() == output.lower()
                or monitored_sink.lower() in output.lower()
                or output.lower() in monitored_sink.lower()
            ):
                rows.append(
                    _check(
                        "inbound feedback loop",
                        False,
                        f"monitor {source!r} and playback {output!r} use the same sink; select headphones on a different sink",
                        warn=True,
                    )
                )
            elif output:
                rows.append(
                    _check(
                        "inbound feedback loop",
                        True,
                        f"monitor {source!r} and playback {output!r} use different sinks",
                    )
                )
            else:
                rows.append(
                    _check(
                        "inbound feedback loop",
                        False,
                        "could not resolve playback sink; set inbound.output_device to a separate headphone sink",
                        warn=True,
                    )
                )
        elif source:
            rows.append(
                _check(
                    "inbound feedback loop",
                    True,
                    f"input {source!r} is not a recognized sink monitor",
                )
            )
        else:
            rows.append(
                _check(
                    "inbound feedback loop",
                    False,
                    "could not determine the monitored source; set inbound.input_device and inbound.output_device",
                    warn=True,
                )
            )
    return rows


def _checked_python_packages(cfg: Config) -> dict[str, str]:
    packages = {
        "numpy": "numpy",
        "sounddevice": "sounddevice",
        "soundfile": "soundfile",
        "soxr": "soxr",
        "onnxruntime": "onnxruntime",
        "llama-cpp-python": "llama_cpp",
        "PyYAML": "yaml",
    }
    if cfg.runtime.mode != "passthrough":
        packages["faster-whisper"] = "faster_whisper"
    tts_active = cfg.runtime.mode != "passthrough" and cfg.tts.enabled
    if tts_active and cfg.tts.backend == "piper":
        packages["piper-tts"] = "piper"
    if tts_active and cfg.tts.backend == "kokoro":
        packages["kokoro-onnx"] = "kokoro_onnx"
    return packages


def _doctor_checks(cfg: Config) -> list[tuple[str, str, str]]:
    from .audio.io import pactl_sinks, pactl_sources

    rows: list[tuple[str, str, str]] = []
    py = sys.version_info
    rows.append(_check("python", py >= (3, 10), f"{py.major}.{py.minor}.{py.micro}"))
    rows.append(_platform_check())
    from .licensing import detect

    position = detect()
    rows.append(
        _check(
            "licensing",
            not position.combined_work,
            position.label,
            warn=position.combined_work,
        )
    )

    llm_requested = cfg.llm.enabled and cfg.runtime.mode != "passthrough"
    for label, mod in _checked_python_packages(cfg).items():
        try:
            __import__(mod)
            rows.append(_check(label, True, _version(label) or "installed"))
        except Exception as exc:  # noqa: BLE001
            cause = f"{type(exc).__name__}: {exc}"
            if label == "llama-cpp-python":
                if llm_requested:
                    detail = (
                        f"not importable ({cause}); optional LLM is enabled. Use "
                        "`./scripts/install_system.sh --with-llm` (source build), "
                        "or run `aivoice run --profile fast_call`"
                    )
                    rows.append(_check(label, False, detail, warn=True))
                else:
                    rows.append(
                        _check(
                            label,
                            True,
                            f"not available ({cause}); optional with current settings",
                        )
                    )
            elif label == "kokoro-onnx":
                rows.append(
                    _check(
                        label,
                        False,
                        f"not importable ({cause}); run `pip install -e '.[kokoro]'` to use tts.backend=kokoro",
                        warn=True,
                    )
                )
            elif label == "piper-tts":
                rows.append(
                    _check(
                        label,
                        False,
                        f"not importable ({cause}); install the TTS extra with "
                        "`pip install 'aivoice[piper]'` or run `./scripts/install_system.sh`",
                        warn=False,
                    )
                )
            else:
                rows.append(
                    _check(
                        label,
                        False,
                        f"not importable ({cause}); repair dependencies with `./scripts/install_system.sh`",
                        warn=False,
                    )
                )

    from .download import required_groups, verify_models
    from .hardware import detect_hardware

    needed = required_groups(cfg)
    for name, ok, msg in verify_models(needed, tier=detect_hardware().tier):
        rows.append(_check(f"model:{name}", ok, msg, warn=not ok))

    sinks: list[str] = []
    sources: list[str] = []
    default_sink = None
    if sys.platform.startswith("win"):
        # Windows has no PulseAudio; report VB-CABLE status instead.
        try:
            from .audio import windows_io

            diag = windows_io.diagnose()
            rows.append(
                _check(
                    "vb-cable",
                    diag.get("vb_cable") is not None,
                    windows_io.vb_cable_instructions(),
                    warn=True,
                )
            )
            rows.append(
                _check(
                    "portaudio devices",
                    diag.get("device_count", 0) > 0,
                    f"{len(diag.get('input_devices', []))} input / "
                    f"{len(diag.get('output_devices', []))} output",
                    warn=True,
                )
            )
        except Exception as exc:  # noqa: BLE001
            rows.append(_check("windows audio", False, str(exc), warn=True))
    elif shutil.which("pactl"):
        try:
            info = subprocess.run(
                ["pactl", "info"], check=False, capture_output=True, text=True, timeout=3
            )
            pulse_ok = info.returncode == 0
            pulse_detail = (
                (info.stdout.splitlines() or ["reachable"])[0]
                if pulse_ok
                else "server not reachable; start PulseAudio/PipeWire, then retry `aivoice doctor`"
            )
        except (OSError, subprocess.SubprocessError) as exc:
            info = None
            pulse_ok = False
            pulse_detail = (
                f"could not query the server ({exc}); start PulseAudio/PipeWire and retry"
            )
        rows.append(_check("pulse/pw-pulse", pulse_ok, pulse_detail, warn=True))
        sinks, sources = pactl_sinks(), pactl_sources()
        if info is not None and info.returncode == 0:
            default_sink = next(
                (
                    line.partition(":")[2].strip()
                    for line in info.stdout.splitlines()
                    if line.lower().startswith("default sink:")
                ),
                None,
            )
        sink_ready = any("AI_Virtual_Mic" in s for s in sinks)
        source_ready = any("AI_Clean_Mic" in s for s in sources)
        rows.append(
            _check(
                "AI_Virtual_Mic sink",
                sink_ready,
                ", ".join(sinks) if sink_ready else "missing; create it with `aivoice route on`",
                warn=True,
            )
        )
        rows.append(
            _check(
                "AI_Clean_Mic source",
                source_ready,
                ", ".join(sources) if source_ready else "missing; create it with `aivoice route on`",
                warn=True,
            )
        )
    else:
        rows.append(
            _check(
                "pactl",
                False,
                "not installed; install pulseaudio-utils or pipewire-pulse for virtual-mic routing",
                warn=True,
            )
        )

    input_devices: list[str] = []
    output_devices: list[str] = []
    default_input = None
    try:
        import sounddevice as sd

        devs = sd.query_devices()
        input_devices = [str(d["name"]) for d in devs if d["max_input_channels"] > 0]
        output_devices = [str(d["name"]) for d in devs if d["max_output_channels"] > 0]
        ins, outs = len(input_devices), len(output_devices)
        if ins and outs:
            device_detail = f"{ins} input / {outs} output"
        else:
            missing = []
            if not ins:
                missing.append("input microphone")
            if not outs:
                missing.append("output device")
            device_detail = (
                f"no {' and '.join(missing)} detected; connect/enable the device, "
                "then run `aivoice devices`"
            )
        rows.append(
            _check("portaudio devices", ins > 0 and outs > 0, device_detail, warn=True)
        )
        if ins:
            default_input = str(sd.query_devices(kind="input")["name"])
    except Exception as exc:  # noqa: BLE001
        rows.append(_check("portaudio devices", False, str(exc), warn=True))
    if not sys.platform.startswith("win"):
        rows.extend(
            _routing_checks(
                cfg,
                sinks=sinks,
                sources=sources,
                input_devices=input_devices,
                output_devices=output_devices,
                default_sink=default_sink,
                default_input=default_input,
            )
        )
    return rows


def cmd_ui(args) -> int:
    from .ui import main as ui_main

    ui_main()
    return 0


def cmd_hardware(args) -> int:
    from .hardware import detect_hardware, physical_cores

    info = detect_hardware()
    print(f"cpu cores (physical): {physical_cores()}")
    print(f"ram: {info.ram_gb} GB")
    print(f"gpu: {info.gpu_name or 'none'} ({info.vram_gb} GB VRAM)")
    print(f"tier: {info.tier}")
    return 0


def cmd_doctor(args) -> int:
    cfg = _cfg(args)
    rows = _doctor_checks(cfg)
    # Add backend detection row
    from aivoice.config import _probe_gpu_backends, suggest_llm_backend

    available = _probe_gpu_backends()
    has_cuda = available.get("cuda", False)
    has_rocm = available.get("rocm", False)
    has_vulkan = available.get("vulkan", False)
    has_metal = available.get("metal", False)

    # Not every subcommand defines --backend, hence getattr with a default.
    if getattr(args, "backend", None):
        backend_label = getattr(args, "backend").upper()  # noqa: B009
    elif has_cuda:
        backend_label = "CUDA"
    elif has_rocm:
        backend_label = "ROCm"
    elif has_vulkan:
        backend_label = "Vulkan"
    elif has_metal:
        backend_label = "Metal"
    elif available.get("oci", False):
        # No traditional GPU; suggest OCI if available
        backend_label = "OCI"
    else:
        # No GPU installed: suggest_llm_backend() reads VRAM/RAM itself and
        # returns "cpu" unless a backend is installed *and* the headroom fits.
        backend_label = suggest_llm_backend().upper()

    rows.append(
        _check(
            "LLM backend",
            True,
            f"detected: {backend_label}",
        )
    )
    if args.json:
        print(json.dumps([{"status": s, "check": c, "detail": d} for s, c, d in rows], indent=2))
    else:
        width = max(len(c) for _, c, _ in rows)
        for status, check, detail in rows:
            mark = {"ok": "[ ok ]", "warn": "[warn]", "fail": "[FAIL]"}[status]
            print(f"{mark} {check:<{width}}  {detail}")
    fails = sum(1 for s, _, _ in rows if s == "fail")
    warns = sum(1 for s, _, _ in rows if s == "warn")
    if not args.json:
        print(f"\n{fails} failure(s), {warns} warning(s)")
    if fails and not args.json:
        print("next: `aivoice download` for models, `sudo ./scripts/install_system.sh` for system libs")
    return 1 if fails else 0


# --------------------------------------------------------------------------- #
# Bench
# --------------------------------------------------------------------------- #
def _stats_row(name: str, st: Stats, audio_s: float | None = None) -> str:
    extra = ""
    if audio_s and st.p50_ms > 0:
        extra = f"  rtf={audio_s / (st.p50_ms / 1000):5.2f}x"
    return f"{name:<14} {st.count:>4}  {st.p50_ms:>8.1f}  {st.p95_ms:>8.1f}  {st.max_ms:>8.1f}{extra}"


def cmd_bench(args) -> int:
    cfg = _cfg(args)
    from .audio.io import read_wav, write_wav
    from .audio.resample import resample
    from .stages.denoise import build_denoiser
    from .stages.llm import Rewriter
    from .stages.stt import Transcriber
    from .stages.tts import Synthesizer
    from .text.chunker import SentenceChunker
    from .text.guard import decide

    print("loading stages...")
    tts = Synthesizer(cfg.tts)
    tts.load()
    stt = Transcriber(cfg.stt)
    stt.load()
    den = build_denoiser(cfg.denoise)
    rewriter = Rewriter(cfg.llm) if not args.skip_llm and cfg.llm.enabled else None
    if rewriter is not None:
        rewriter.load()

    if args.audio:
        audio16, _ = read_wav(args.audio, target_rate=16000)
        speech = "This is a benchmark of the full voice pipeline."
    else:
        speech = (
            "Hi, this is a latency benchmark for the voice pipeline. "
            "It checks denoising, speech recognition, grammar correction, and speech synthesis."
        )
        y, sr = tts.synthesize(speech, profile=cfg.runtime.profile)
        audio16 = resample(y, sr, 16000)
        write_wav("out/bench_input.wav", audio16, 16000)
        print(f"generated out/bench_input.wav with {cfg.tts.backend}")

    rng = __import__("numpy").random.default_rng(7)
    noisy = (audio16 + rng.normal(0, 0.015, audio16.shape)).astype("float32")

    results: dict[str, Stats] = {}
    results["denoise"] = benchmark(lambda: den.process(noisy, 16000), warmup=1, repeat=args.repeat)
    results["stt"] = benchmark(lambda: stt.transcribe(audio16), warmup=1, repeat=args.repeat)
    results["tts"] = benchmark(
        lambda: tts.synthesize(
            "The quarterly review is scheduled for Tuesday at four thirty.",
            profile=cfg.runtime.profile,
        ),
        warmup=1, repeat=args.repeat,
    )
    if rewriter is not None:
        results["llm"] = benchmark(
            # cache=False: the same sentence every iteration would otherwise be
            # a cache hit, reporting ~0 ms for the most expensive stage.
            lambda: rewriter.rewrite(
                "i has went to the market yesterday and the price is 4500 rupees", cache=False
            ),
            warmup=1, repeat=max(2, min(3, args.repeat)),
        )
    # Pure-CPU micro benchmarks.
    t0 = time.perf_counter()
    for _ in range(2000):
        decide("i has went to the market yesterday")
    results["guard"] = Stats(2000, (time.perf_counter() - t0) * 1000 / 2000, 0, 0, 0, 0, 0)
    results["guard"].p50_ms = results["guard"].p95_ms = results["guard"].mean_ms
    t0 = time.perf_counter()
    ch = SentenceChunker()
    for _ in range(500):
        ch.feed("The quick brown fox, jumps over the lazy dog; and then it runs away. ")
    results["chunker"] = Stats(500, (time.perf_counter() - t0) * 1000 / 500, 0, 0, 0, 0, 0)
    results["chunker"].p50_ms = results["chunker"].p95_ms = results["chunker"].mean_ms

    print(f"\naudio: {len(audio16) / 16000:.2f} s @ 16 kHz\n")
    print(f"{'stage':<14} {'n':>4}  {'p50 ms':>8}  {'p95 ms':>8}  {'max ms':>8}")
    for name, st in results.items():
        print(_stats_row(name, st, len(audio16) / 16000 if name in ("denoise", "stt") else None))

    stage_totals = {k: v.p95_ms for k, v in results.items() if k in ("denoise", "stt", "llm", "tts")}
    bottleneck = max(stage_totals, key=lambda k: stage_totals[k]) if stage_totals else "none"
    print(f"\nbottleneck (p95): {bottleneck}")
    print("note: end-to-end perceived latency is lower than the sum because TTS starts on the first clause.")

    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "audio_s": len(audio16) / 16000,
        "bottleneck": bottleneck,
        "stages": {
            k: {"count": v.count, "p50_ms": round(v.p50_ms, 2), "p95_ms": round(v.p95_ms, 2),
                "max_ms": round(v.max_ms, 2)}
            for k, v in results.items()
        },
    }
    path = Path(args.json)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"wrote {path}")
    return 0


# --------------------------------------------------------------------------- #
# Selftest
# --------------------------------------------------------------------------- #
def _token_overlap(expected: str, got: str) -> float:
    norm = lambda s: re.findall(r"[a-z0-9']+", s.lower())
    a, b = norm(expected), norm(got)
    if not a:
        return 1.0
    hit = sum(1 for w in a if w in b)
    return hit / len(a)


def cmd_selftest(args) -> int:
    cfg = _cfg(args)
    from .audio.io import write_wav
    from .audio.resample import resample
    from .pipeline import Pipeline
    from .stages.llm import Rewriter
    from .stages.stt import Transcriber
    from .stages.tts import Synthesizer

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    expected = "The quarterly review is scheduled for Tuesday at four thirty."
    checks: list[tuple[str, bool, str]] = []
    timings: dict[str, float] = {}

    try:
        tts = Synthesizer(cfg.tts)
        tts.load()
        t0 = time.perf_counter()
        y, sr = tts.synthesize(expected, profile=cfg.runtime.profile)
        timings["tts_ms"] = (time.perf_counter() - t0) * 1000
        write_wav(out / "tts.wav", y, sr)
        checks.append(("tts synthesis", y.size > sr * 0.5, f"{len(y) / sr:.2f}s @ {sr}Hz"))
    except AIVoiceError as exc:
        checks.append(("tts synthesis", False, str(exc)))
        return _report(checks, timings)

    try:
        stt = Transcriber(cfg.stt)
        stt.load()
        stt.warmup()
        t0 = time.perf_counter()
        tr = stt.transcribe(resample(y, sr, 16000), 16000)
        timings["stt_ms"] = (time.perf_counter() - t0) * 1000
        overlap = _token_overlap(expected, tr.text)
        checks.append(("stt round trip", overlap >= 0.6, f"{overlap:.0%} words matched: {tr.text!r}"))
    except AIVoiceError as exc:
        checks.append(("stt round trip", False, str(exc)))

    if cfg.llm.enabled:
        try:
            rw = Rewriter(cfg.llm)
            rw.load()
            rw.warmup()
            t0 = time.perf_counter()
            fixed = rw.rewrite("i has went to the market yesterday and the price is 4500 rupees")
            timings["llm_ms"] = (time.perf_counter() - t0) * 1000
            checks.append(("llm rewrite", bool(fixed) and fixed[0].isupper(),
                           f"{fixed!r} ({timings['llm_ms']:.0f} ms)"))
        except AIVoiceError as exc:
            checks.append(("llm rewrite", False, str(exc)))

    try:
        pipe = Pipeline(cfg)
        t0 = time.perf_counter()
        res = pipe.process_file(out / "tts.wav", out / "roundtrip.wav", use_vad=True)
        timings["roundtrip_ms"] = (time.perf_counter() - t0) * 1000
        ok = Path(res.output_wav).exists() and Path(res.output_wav).stat().st_size > 1000
        checks.append(("full file round trip", ok, f"{res.action}/{res.reason}, out={res.output_text!r}"))
    except AIVoiceError as exc:
        checks.append(("full file round trip", False, str(exc)))

    return _report(checks, timings)


def _report(checks: list[tuple[str, bool, str]], timings: dict[str, float]) -> int:
    width = max((len(c) for c, _, _ in checks), default=10)
    print()
    for name, ok, detail in checks:
        print(f"{'[ ok ]' if ok else '[FAIL]'} {name:<{width}}  {detail}")
    if timings:
        print("\ntimings: " + ", ".join(f"{k}={v:.0f}" for k, v in timings.items()))
    failed = sum(1 for _, ok, _ in checks if not ok)
    print(f"\n{'SELFTEST PASSED' if failed == 0 else f'SELFTEST FAILED ({failed})'}")
    return 0 if failed == 0 else 1


# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    handlers = {
        "run": cmd_run, "once": cmd_once, "say": cmd_say, "transcribe": cmd_transcribe,
        "inbound": cmd_inbound, "bench": cmd_bench, "selftest": cmd_selftest,
        "doctor": cmd_doctor, "ui": cmd_ui, "hardware": cmd_hardware, "devices": cmd_devices, "route": cmd_route,
        "profile": cmd_profile, "packs": cmd_packs, "download": cmd_download,
        "config": cmd_config, "glossary": cmd_glossary, "support": cmd_support,
        "setup": cmd_setup, "cloud-serve": cmd_cloud_serve, "consent": cmd_consent, "license": cmd_license,
        "upgrade": cmd_upgrade, "privacy": cmd_privacy,
    }
    from .lock import acquire as _acquire_lock

    lock = None
    try:
        # The live commands publish to one virtual microphone and one log file;
        # a second instance must be refused, not allowed to garble the audio.
        if args.cmd in ("run", "inbound"):
            lock = _acquire_lock()
        return handlers[args.cmd](args)
    except AIVoiceError as exc:
        return _fail(exc)
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return 130
    except OSError as exc:
        # Permission denied, disk full, missing directory: a user-facing problem,
        # not a crash. AIVOICE_DEBUG=1 keeps the traceback for bug reports.
        if os.environ.get("AIVOICE_DEBUG"):
            raise
        print(f"error: {exc}", file=sys.stderr)
        print(
            "  hint: check that AIVOICE_ROOT and the output path are writable; "
            "run `aivoice support` for a diagnostics bundle",
            file=sys.stderr,
        )
        return 1
    except Exception as exc:
        # Anything unexpected is a bug, but a paid desktop tool must say so in
        # one line. AIVOICE_DEBUG=1 keeps the traceback for the bug report.
        if os.environ.get("AIVOICE_DEBUG"):
            raise
        print(f"error: unexpected internal error: {type(exc).__name__}: {exc}", file=sys.stderr)
        print(
            "  hint: re-run with AIVOICE_DEBUG=1 and attach the output of "
            "`aivoice support` to a bug report",
            file=sys.stderr,
        )
        return 1
    finally:
        if lock is not None:
            lock.release()


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
