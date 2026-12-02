"""Resumable, checksum-verified model downloader.

Full footprint including optional Kokoro: ~1.6 GB
    Qwen 2.5 1.5B Q4_K_M  1.1 GB  (default LLM, ungated, Apache-2.0)
    Piper voice + config    63 MB  (default, ~10x faster on CPU)
    Whisper base.en       151 MB  (default STT; better noisy accuracy)
    Whisper tiny           78 MB  (kept as a low-power fallback)
    Silero VAD int8        0.6 MB
    Kokoro fp32 + voices   354 MB  (optional; separate download)

Every file lands atomically (`.part` -> rename) and is verified by size and,
where the publisher provides one, SHA-256.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from .config import PROJECT_ROOT
from .errors import AIVoiceError, ModelMissingError

MODELS_DIR = PROJECT_ROOT / "models"
MANIFEST = MODELS_DIR / "manifest.json"

# The Gemma weights are governed by the Gemma Terms of Use, not by this
# project's MIT licence. Fetching them is therefore a separate, recorded
# acknowledgment: an enterprise buyer asks who accepted those terms.
GEMMA_TERMS_URL = "https://ai.google.dev/gemma/terms"
TERMS_ACK_VERSION = "1.0"
TERMS_GROUPS: frozenset[str] = frozenset()  # all default models are MIT/Apache-2.0 (ungated)
_HF = "https://huggingface.co"
_KOKORO = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1"
_CHUNK = 1 << 20


@dataclass(frozen=True)
class Artifact:
    group: str
    name: str
    url: str
    dest: str
    size: int
    sha256: str | None = None
    min_tier: str = "entry_cpu"
    tiers: frozenset[str] | None = None


ARTIFACTS: tuple[Artifact, ...] = (
    # ---- STT: Systran/faster-whisper-tiny (CTranslate2 INT8) ----
    Artifact("stt", "whisper config", f"{_HF}/Systran/faster-whisper-tiny/resolve/main/config.json",
             "faster-whisper-tiny/config.json", 2249),
    Artifact("stt", "whisper weights", f"{_HF}/Systran/faster-whisper-tiny/resolve/main/model.bin",
             "faster-whisper-tiny/model.bin", 75538270,
             "dcb76c6586fc06cbdac6dd21f14cfd129cc4cdd9dce19bf4ffa62e59cbe6e6d1"),
    Artifact("stt", "whisper tokenizer", f"{_HF}/Systran/faster-whisper-tiny/resolve/main/tokenizer.json",
             "faster-whisper-tiny/tokenizer.json", 2203239),
    Artifact("stt", "whisper vocab", f"{_HF}/Systran/faster-whisper-tiny/resolve/main/vocabulary.txt",
             "faster-whisper-tiny/vocabulary.txt", 459861),
    # ---- STT: Systran/faster-whisper-base.en (default; better noisy accuracy) ----
    Artifact("stt", "whisper base.en config", f"{_HF}/Systran/faster-whisper-base.en/resolve/main/config.json",
             "faster-whisper-base.en/config.json", 2227,
             "f3bc3821e9fc76a27bae538e11ae5b677dcdd352b4600429ce7951d398569aeb"),
    Artifact("stt", "whisper base.en weights", f"{_HF}/Systran/faster-whisper-base.en/resolve/main/model.bin",
             "faster-whisper-base.en/model.bin", 145216508,
             "2a166925539a16005f14ff328359f9b9adb9dc4fb631bb3b227526862e93e2ef"),
    Artifact("stt", "whisper base.en tokenizer", f"{_HF}/Systran/faster-whisper-base.en/resolve/main/tokenizer.json",
             "faster-whisper-base.en/tokenizer.json", 2128466,
             "929c5252409436dce1b38a75d1abbcb5e132d170d8e324e4e04ed915fa2d22df"),
    Artifact("stt", "whisper base.en vocab", f"{_HF}/Systran/faster-whisper-base.en/resolve/main/vocabulary.txt",
             "faster-whisper-base.en/vocabulary.txt", 422309,
             "ff77588746d3a2595d32ab5b69ffd7b95ce2441ac57533cb66fc3eb575a115cf"),
    # ---- STT (extra): multilingual base + small.en for noisy/multilingual use ----
    # Opt-in via `aivoice download --only stt-extra`. These are NOT in the default
    # download to keep the footprint (~0.95 GB) small; fetch them when you need
    # non-English transcription (base) or better noisy-audio accuracy (small.en,
    # ~2.3x slower than base.en).
    Artifact("stt-extra", "whisper base (multilingual) config", f"{_HF}/Systran/faster-whisper-base/resolve/main/config.json",
             "faster-whisper-base/config.json", 2309),
    Artifact("stt-extra", "whisper base (multilingual) weights", f"{_HF}/Systran/faster-whisper-base/resolve/main/model.bin",
             "faster-whisper-base/model.bin", 145217532),
    Artifact("stt-extra", "whisper base (multilingual) tokenizer", f"{_HF}/Systran/faster-whisper-base/resolve/main/tokenizer.json",
             "faster-whisper-base/tokenizer.json", 2203239),
    Artifact("stt-extra", "whisper base (multilingual) vocab", f"{_HF}/Systran/faster-whisper-base/resolve/main/vocabulary.txt",
             "faster-whisper-base/vocabulary.txt", 459861),
    Artifact("stt-extra", "whisper small.en config", f"{_HF}/Systran/faster-whisper-small.en/resolve/main/config.json",
             "faster-whisper-small.en/config.json", 2657),
    Artifact("stt-extra", "whisper small.en weights", f"{_HF}/Systran/faster-whisper-small.en/resolve/main/model.bin",
             "faster-whisper-small.en/model.bin", 483545366),
    Artifact("stt-extra", "whisper small.en tokenizer", f"{_HF}/Systran/faster-whisper-small.en/resolve/main/tokenizer.json",
             "faster-whisper-small.en/tokenizer.json", 2128466),
    Artifact("stt-extra", "whisper small.en vocab", f"{_HF}/Systran/faster-whisper-small.en/resolve/main/vocabulary.txt",
             "faster-whisper-small.en/vocabulary.txt", 422309),
    # ---- STT: faster-whisper large-v3-turbo (gpu tier) ----
    Artifact("stt", "whisper large-v3-turbo config", f"{_HF}/mobiuslabsgmbh/faster-whisper-large-v3-turbo/resolve/main/config.json",
             "faster-whisper-large-v3-turbo/config.json", 0, None, tiers=frozenset({"gpu_ultra"})),
    Artifact("stt", "whisper large-v3-turbo weights", f"{_HF}/mobiuslabsgmbh/faster-whisper-large-v3-turbo/resolve/main/model.bin",
             "faster-whisper-large-v3-turbo/model.bin", 1617884929,
             "e76620f83d5f5b69efd3d87e3dc180c1bd21df9fbebacfd4335e5e1efcc018da", tiers=frozenset({"gpu_ultra"})),
    Artifact("stt", "whisper large-v3-turbo preprocessor", f"{_HF}/mobiuslabsgmbh/faster-whisper-large-v3-turbo/resolve/main/preprocessor_config.json",
             "faster-whisper-large-v3-turbo/preprocessor_config.json", 0, None, tiers=frozenset({"gpu_ultra"})),
    Artifact("stt", "whisper large-v3-turbo tokenizer", f"{_HF}/mobiuslabsgmbh/faster-whisper-large-v3-turbo/resolve/main/tokenizer.json",
             "faster-whisper-large-v3-turbo/tokenizer.json", 2710337, None, tiers=frozenset({"gpu_ultra"})),
    Artifact("stt", "whisper large-v3-turbo vocab", f"{_HF}/mobiuslabsgmbh/faster-whisper-large-v3-turbo/resolve/main/vocabulary.json",
             "faster-whisper-large-v3-turbo/vocabulary.json", 0, None, tiers=frozenset({"gpu_ultra"})),
    # ---- VAD: Silero v5 ONNX (uint8) ----
    Artifact("vad", "silero vad", f"{_HF}/onnx-community/silero-vad/resolve/main/onnx/model_uint8.onnx",
             "silero_vad_int8.onnx", 639335,
             "982c96dc518784fb9d19bc7f56cc8252473b020e4f2099f32049e4ad0b3b43e7"),
    # ---- LLM: Qwen 2.5 1.5B Instruct Q4_K_M (Apache-2.0, ungated) ----
    Artifact("llm", "qwen 2.5 1.5b", f"{_HF}/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf",
             "qwen2.5-1.5b-instruct-q4_k_m.gguf", 1117320736,
             "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e", tiers=frozenset({"mid_tier"})),
    # Qwen 2.5 variants per tier.
    Artifact("llm", "qwen 2.5 0.5b", f"{_HF}/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf",
             "qwen2.5-0.5b-instruct-q4_k_m.gguf", 491400032, None, tiers=frozenset({"entry_cpu"})),
    Artifact("llm", "qwen 2.5 3b", f"{_HF}/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/main/qwen2.5-3b-instruct-q4_k_m.gguf",
             "qwen2.5-3b-instruct-q4_k_m.gguf", 2104932768, None, tiers=frozenset({"gpu_ultra"})),
    # ---- Optional TTS: Kokoro-82M fp32 + voice styles ----
    # fp32 is deliberately the default: on CPUs without VNNI the int8 graph's
    # ConvInteger kernels are ~2x SLOWER than fp32 (measured), and fp32 sounds
    # better. Point tts.model_path at the int8 file if your CPU prefers it.
    Artifact("kokoro", "kokoro fp32", f"{_KOKORO}/kokoro-v1.0.onnx",
             "kokoro-v1.0.onnx", 325505369,
             "beb0d1848dee9a49da392cc3df26958d46cfa35d321edf434f52949153f0df3a"),
    Artifact("kokoro", "kokoro voices", f"{_KOKORO}/voices-v1.0.bin",
             "voices-v1.0.bin", 28214398,
             "bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d"),
    # ---- TTS: Piper medium voice (default; RTF ~0.1 on CPU) ----
    # en_US-joe-medium is CC0 across its whole training chain (its base is the
    # CC0 nl_BE rdh voice), so it is cleared for commercial use without
    # attribution. Voices derived from the Blizzard 2013 Lessac corpus (which
    # is research-only) must not be used as the shipping default.
    Artifact("tts", "piper voice", f"{_HF}/rhasspy/piper-voices/resolve/main/en/en_US/joe/medium/en_US-joe-medium.onnx",
             "piper/en_US-joe-medium.onnx", 63221984,
             "abf4b998e34045cbd00eaf050de2de620f81ded6eb8b85a24b022a1c2b3f08d2"),
    Artifact("tts", "piper config", f"{_HF}/rhasspy/piper-voices/resolve/main/en/en_US/joe/medium/en_US-joe-medium.onnx.json",
             "piper/en_US-joe-medium.onnx.json", 6284,
             "9b91a652090ffa8a49e36569afa9acc8ead2b3a22a950e8e6ca11914f3e85d56"),
)


class ModelTermsError(AIVoiceError):
    """The model's own terms have not been accepted yet."""


def _data_base(root: str | Path | None = None) -> Path:
    return Path(root).expanduser() if root else PROJECT_ROOT


def terms_ack_path(root: str | Path | None = None) -> Path:
    return _data_base(root) / "licenses" / "model-terms.json"


def terms_accepted(root: str | Path | None = None) -> bool:
    """True when this exact acknowledgment text version was accepted."""
    path = terms_ack_path(root)
    if not path.exists():
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return str(data.get("version")) == TERMS_ACK_VERSION and bool(data.get("accepted_at"))


def record_terms_acceptance(
    *, root: str | Path | None = None, accepted_by: str | None = None
) -> Path:
    """Record the acknowledgment atomically; returns the file that proves it."""
    path = terms_ack_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": TERMS_ACK_VERSION,
        "terms_url": GEMMA_TERMS_URL,
        "accepted_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "accepted_by": accepted_by or os.environ.get("USER") or "unknown",
        "ack": (
            "I accept the Gemma Terms of Use for the Gemma weights this tool "
            "downloads, and I will flow their use restrictions into my own "
            "end-user agreement."
        ),
    }
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def require_terms(group: str, *, root: str | Path | None = None) -> None:
    """Refuse to fetch weights whose terms have not been accepted."""
    if group not in TERMS_GROUPS or terms_accepted(root):
        return
    raise ModelTermsError(
        "the LLM weights are governed by the Gemma Terms of Use, not MIT, and have not been accepted",
        hint=(
            f"read {GEMMA_TERMS_URL}, then re-run `aivoice download --accept-model-terms` "
            "(or download the other groups one at a time with --only stt|vad|tts)"
        ),
    )


def _human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{int(n)} B"
        n /= 1024
    return f"{n:.1f} GB"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(_CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def _load_manifest() -> dict:
    if MANIFEST.exists():
        try:
            return json.loads(MANIFEST.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
    return {}


def _save_manifest(data: dict) -> None:
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    tmp = MANIFEST.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, MANIFEST)


def _progress(done: int, total: int, label: str, last: list[float]) -> None:
    now = time.monotonic()
    if now - last[0] < 0.5 and done < total:
        return
    last[0] = now
    pct = 100.0 * done / total if total else 0.0
    bar_len = 28
    filled = int(bar_len * pct / 100)
    bar = "#" * filled + "-" * (bar_len - filled)
    print(f"\r  {label:<16} [{bar}] {pct:5.1f}%  {_human(done)}/{_human(total)}", end="", flush=True)


def download_one(art: Artifact, *, force: bool = False, verify: bool = False,
                progress_cb=None, index: int = 0, total_files: int = 1) -> bool:
    """Returns True if a download happened, False if already present."""
    dest = MODELS_DIR / art.dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not force:
        if (not art.size) or dest.stat().st_size == art.size:
            if verify and art.sha256:
                if _sha256(dest) != art.sha256:
                    print(f"  checksum mismatch for {art.dest}; re-downloading")
                else:
                    print(f"  [ok] {art.name} ({_human(art.size)})")
                    return False
            else:
                print(f"  [ok] {art.name} ({_human(art.size)})")
                return False
        else:
            print(f"  size mismatch for {art.dest}; re-downloading")

    part = dest.with_suffix(dest.suffix + ".part")
    if art.size and part.exists() and part.stat().st_size >= art.size:
        part.unlink()  # corrupt/oversized partial: start clean
    if force and part.exists():
        part.unlink()
    for attempt in range(1, 4):
        pos = part.stat().st_size if part.exists() else 0
        headers = {"User-Agent": "aivoice/1.0"}
        if os.environ.get("HF_TOKEN"):
            headers["Authorization"] = f"Bearer {os.environ['HF_TOKEN']}"
        if pos:
            headers["Range"] = f"bytes={pos}-"
        req = urllib.request.Request(art.url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                if pos and resp.status == 200:
                    pos = 0  # server ignored Range
                mode = "ab" if pos else "wb"
                total = art.size
                done = pos
                last = [0.0]
                speed_last = [time.monotonic(), pos]
                with part.open(mode) as fh:
                    while True:
                        block = resp.read(_CHUNK)
                        if not block:
                            break
                        fh.write(block)
                        done += len(block)
                        _progress(done, total, art.name, last)
                        if progress_cb is not None:
                            now = time.monotonic()
                            dt = now - speed_last[0]
                            speed = (done - speed_last[1]) / dt if dt > 0 else 0.0
                            if dt >= 0.5:
                                speed_last[0] = now
                                speed_last[1] = done
                            pct = (100.0 * done / total) if total else 0.0
                            progress_cb({
                                "name": art.name,
                                "index": index,
                                "total": total_files,
                                "done": done,
                                "total_bytes": total,
                                "percent": pct,
                                "speed_mbps": speed / 1e6,
                            })
                print()
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            print(f"\n  attempt {attempt}/3 failed for {art.name}: {exc}")
            if attempt == 3:
                raise ModelMissingError(
                    f"could not download {art.name}",
                    hint=f"check network access to {art.url}",
                ) from exc
            time.sleep(2 * attempt)
            continue
        if (not art.size) or part.stat().st_size == art.size:
            if art.sha256:
                got = _sha256(part)
                if got != art.sha256:
                    part.unlink()
                    raise ModelMissingError(
                        f"checksum mismatch for {art.name}",
                        hint=f"expected {art.sha256[:16]}..., got {got[:16]}...",
                    )
            os.replace(part, dest)
            return True
        part.unlink(missing_ok=True)
        print(f"  incomplete {art.name} ({part.stat().st_size if part.exists() else 0}/{art.size}); retrying")
    raise ModelMissingError(f"failed to download {art.name}")


def download_all(
    *,
    only: str | None = None,
    force: bool = False,
    verify: bool = False,
    accepted_terms: bool = False,
    root: str | Path | None = None,
    tier: str | None = None,
    progress_cb=None,
) -> dict:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    if only == "chatterbox":
        print("Chatterbox TTS is installed via pip, not downloaded here.")
        print("  pip install chatterbox-tts   (GPU recommended; model auto-downloads on first use)")
        return {}
    from .hardware import detect_hardware as _dh

    if tier is None:
        tier = _dh().tier
    selected = [
        a for a in ARTIFACTS
        if (a.group == only or (only is None and a.group in ("stt", "vad", "llm", "tts", "kokoro")))
        and (only is not None or (a.tiers is None or tier in a.tiers))
    ]
    for group in {a.group for a in selected} & TERMS_GROUPS:
        if accepted_terms and not terms_accepted(root):
            record_terms_acceptance(root=root)
        require_terms(group, root=root)
    if not selected:
        raise ModelMissingError(
            f"unknown group {only!r}", hint="choose stt|vad|llm|tts|kokoro"
        )
    total = sum(a.size for a in selected)
    print(f"models -> {MODELS_DIR}  ({len(selected)} files, {_human(total)})")
    manifest = _load_manifest()
    started = time.time()
    for i, art in enumerate(selected, start=1):
        print(f"[{art.group}] {art.name}  {_human(art.size)}")
        if progress_cb is not None:
            progress_cb({"name": art.name, "index": i, "total": len(selected),
                         "done": 0, "total_bytes": art.size, "percent": 0.0,
                         "speed_mbps": 0.0, "file_start": True})
        download_one(art, force=force, verify=verify, progress_cb=progress_cb,
                     index=i, total_files=len(selected))
        manifest[art.dest] = {
            "sha256": art.sha256,
            "size": art.size,
            "url": art.url,
            "downloaded_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        _save_manifest(manifest)
    print(f"done in {time.time() - started:.1f}s")
    return manifest


def verify_models(groups: set[str] | None = None) -> list[tuple[str, bool, str]]:
    """Return (file, ok, message) for doctor/selftest."""
    out: list[tuple[str, bool, str]] = []
    for art in ARTIFACTS:
        if groups is not None and art.group not in groups:
            continue
        dest = MODELS_DIR / art.dest
        if not dest.exists():
            out.append(
                (art.dest, False, f"missing; run `aivoice download --only {art.group}`")
            )
            continue
        size = dest.stat().st_size
        if size != art.size:
            out.append(
                (
                    art.dest,
                    False,
                    f"size {size} != {art.size}; repair with `aivoice download --only {art.group} --force --verify`",
                )
            )
            continue
        if art.sha256:
            got = _sha256(dest)
            out.append(
                (
                    art.dest,
                    got == art.sha256,
                    "sha256 ok"
                    if got == art.sha256
                    else f"sha256 mismatch; repair with `aivoice download --only {art.group} --force --verify`",
                )
            )
        else:
            out.append((art.dest, True, "size ok"))
    return out


def models_present() -> bool:
    return all((MODELS_DIR / a.dest).exists() for a in ARTIFACTS)


def disk_free_gb() -> float:
    return shutil.disk_usage(MODELS_DIR if MODELS_DIR.exists() else PROJECT_ROOT).free / 1e9


__all__ = [
    "ARTIFACTS",
    "GEMMA_TERMS_URL",
    "MODELS_DIR",
    "ModelTermsError",
    "download_all",
    "download_one",
    "models_present",
    "record_terms_acceptance",
    "require_terms",
    "terms_accepted",
    "terms_ack_path",
    "verify_models",
]
