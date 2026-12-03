"""Resumable, checksum-verified model downloader.

Download footprint (decimal units, matching `aivoice download`, which
installs the groups the active config needs -- the same set `aivoice doctor`
verifies):

    Mid-tier CPU, default Piper config: 2.0 GB (1.9 GiB), 20 files
        Qwen 2.5 1.5B Q4_K_M  1.1 GB  (default LLM, ungated, Apache-2.0)
        Whisper small         486 MB  (multilingual fallback/Urdu)
        Whisper base.en       148 MB  (default STT; better noisy accuracy)
        Whisper base          148 MB  (multilingual auto-detect/translation)
        Whisper tiny           78 MB  (low-power fallback)
        Piper voice + config   63 MB  (default TTS, ~10x faster on CPU)
        Silero VAD int8       0.6 MB
    Entry CPU: 1.4 GB (Qwen 0.5B 469 MB instead of 1.5B).
    GPU ultra: 4.7 GB (Qwen 3B 2.0 GB + Whisper large-v3-turbo 1.6 GB).
    `tts.backend: kokoro` swaps Piper's 63 MB for the 354 MB Kokoro pair:
    2.3 GB mid-tier, 1.7 GB entry, 4.9 GB GPU. `aivoice download --only
    kokoro` fetches it without a config change.
    A disabled backend is never fetched: `llm.enabled: false` drops Qwen,
    `tts.enabled: false` drops TTS, a non-Silero VAD drops the VAD file, and
    `runtime.mode: passthrough` downloads nothing at all.
    Optional: `--only stt-extra` small.en 486 MB, `--only tts-extra`
    Spanish + Urdu voices 142 MB.

Every file lands atomically (`.part` -> rename) and is verified by size and
SHA-256 before it is renamed into place.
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

from .config import PROJECT_ROOT, Config, load_config
from .errors import ModelMissingError

MODELS_DIR = PROJECT_ROOT / "models"

# All shipped model weights are MIT/Apache-2.0 (or CC0 for Piper); no separate
# terms acknowledgment is required.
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
             "faster-whisper-tiny/config.json", 2249,
             "a73a28cdfe1c43ccc7202fa333d1f89c202477271407ae9a7f19afa52039cac8"),
    Artifact("stt", "whisper weights", f"{_HF}/Systran/faster-whisper-tiny/resolve/main/model.bin",
             "faster-whisper-tiny/model.bin", 75538270,
             "dcb76c6586fc06cbdac6dd21f14cfd129cc4cdd9dce19bf4ffa62e59cbe6e6d1"),
    Artifact("stt", "whisper tokenizer", f"{_HF}/Systran/faster-whisper-tiny/resolve/main/tokenizer.json",
             "faster-whisper-tiny/tokenizer.json", 2203239,
             "fb7b63191e9bb045082c79fd742a3106a12c99513ab30df4a0d47fa6cb6fd0ab"),
    Artifact("stt", "whisper vocab", f"{_HF}/Systran/faster-whisper-tiny/resolve/main/vocabulary.txt",
             "faster-whisper-tiny/vocabulary.txt", 459861,
             "34ce3fe1c5041027b3f8d42912270993f986dbc4bb34cf27f951e34a1e453913"),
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
    # ---- STT: multilingual base (default; enables auto-detect and translation) ----
    Artifact("stt", "whisper base (multilingual) config", f"{_HF}/Systran/faster-whisper-base/resolve/main/config.json",
             "faster-whisper-base/config.json", 2309,
             "56a6d8110d311f19c8f0471e562832c7527f146b567275bfca59fcf7c184da9a"),
    Artifact("stt", "whisper base (multilingual) weights", f"{_HF}/Systran/faster-whisper-base/resolve/main/model.bin",
             "faster-whisper-base/model.bin", 145217532,
             "d01c3014881c9c6f3133c182f3d2887eb6ca1c789a7538c5c007196857a0a6a9"),
    Artifact("stt", "whisper base (multilingual) tokenizer", f"{_HF}/Systran/faster-whisper-base/resolve/main/tokenizer.json",
             "faster-whisper-base/tokenizer.json", 2203239,
             "fb7b63191e9bb045082c79fd742a3106a12c99513ab30df4a0d47fa6cb6fd0ab"),
    Artifact("stt", "whisper base (multilingual) vocab", f"{_HF}/Systran/faster-whisper-base/resolve/main/vocabulary.txt",
             "faster-whisper-base/vocabulary.txt", 459861,
             "34ce3fe1c5041027b3f8d42912270993f986dbc4bb34cf27f951e34a1e453913"),
    # ---- STT: multilingual small (default; better non-English/Urdu accuracy) ----
    Artifact("stt", "whisper small (multilingual) config", f"{_HF}/Systran/faster-whisper-small/resolve/main/config.json",
             "faster-whisper-small/config.json", 2370,
             "b55496ac7940a7ae47d2c01eab40edfd8701feec1229d9cce3b40014383fb828"),
    Artifact("stt", "whisper small (multilingual) weights", f"{_HF}/Systran/faster-whisper-small/resolve/main/model.bin",
             "faster-whisper-small/model.bin", 483546902,
             "3e305921506d8872816023e4c273e75d2419fb89b24da97b4fe7bce14170d671"),
    Artifact("stt", "whisper small (multilingual) tokenizer", f"{_HF}/Systran/faster-whisper-small/resolve/main/tokenizer.json",
             "faster-whisper-small/tokenizer.json", 2203239,
             "fb7b63191e9bb045082c79fd742a3106a12c99513ab30df4a0d47fa6cb6fd0ab"),
    Artifact("stt", "whisper small (multilingual) vocab", f"{_HF}/Systran/faster-whisper-small/resolve/main/vocabulary.txt",
             "faster-whisper-small/vocabulary.txt", 459861,
             "34ce3fe1c5041027b3f8d42912270993f986dbc4bb34cf27f951e34a1e453913"),
    # ---- STT: faster-whisper small.en (opt-in via `--only stt-extra`) ----
    Artifact("stt-extra", "whisper small.en config", f"{_HF}/Systran/faster-whisper-small.en/resolve/main/config.json",
             "faster-whisper-small.en/config.json", 2657,
             "666a9605530ac1f61fa8177f3702b4dacec9966749e42610839fcc32661d5fae"),
    Artifact("stt-extra", "whisper small.en weights", f"{_HF}/Systran/faster-whisper-small.en/resolve/main/model.bin",
             "faster-whisper-small.en/model.bin", 483545366,
             "62b2a45b05ee59acb4a5341b33ee35e041395d378d418a18acfe4c9e768ee37a"),
    Artifact("stt-extra", "whisper small.en tokenizer", f"{_HF}/Systran/faster-whisper-small.en/resolve/main/tokenizer.json",
             "faster-whisper-small.en/tokenizer.json", 2128466,
             "929c5252409436dce1b38a75d1abbcb5e132d170d8e324e4e04ed915fa2d22df"),
    Artifact("stt-extra", "whisper small.en vocab", f"{_HF}/Systran/faster-whisper-small.en/resolve/main/vocabulary.txt",
             "faster-whisper-small.en/vocabulary.txt", 422309,
             "ff77588746d3a2595d32ab5b69ffd7b95ce2441ac57533cb66fc3eb575a115cf"),
    # ---- STT: faster-whisper large-v3-turbo (GPU tier only) ----
    Artifact("stt", "whisper large-v3-turbo config", f"{_HF}/mobiuslabsgmbh/faster-whisper-large-v3-turbo/resolve/main/config.json",
             "faster-whisper-large-v3-turbo/config.json", 2263,
             "b0253ea6c0d3bea6b1e19e91a02acfd3b53f4467362efcb5a3e6b16c9b3a9b7e",
             tiers=frozenset({"gpu_ultra"})),
    Artifact("stt", "whisper large-v3-turbo weights", f"{_HF}/mobiuslabsgmbh/faster-whisper-large-v3-turbo/resolve/main/model.bin",
             "faster-whisper-large-v3-turbo/model.bin", 1617884929,
             "e76620f83d5f5b69efd3d87e3dc180c1bd21df9fbebacfd4335e5e1efcc018da",
             tiers=frozenset({"gpu_ultra"})),
    Artifact("stt", "whisper large-v3-turbo preprocessor", f"{_HF}/mobiuslabsgmbh/faster-whisper-large-v3-turbo/resolve/main/preprocessor_config.json",
             "faster-whisper-large-v3-turbo/preprocessor_config.json", 340,
             "7ccc62c6f2765af1f3b46c00c9b5894426835a05021c8b9c01eecb6dfb542711",
             tiers=frozenset({"gpu_ultra"})),
    Artifact("stt", "whisper large-v3-turbo tokenizer", f"{_HF}/mobiuslabsgmbh/faster-whisper-large-v3-turbo/resolve/main/tokenizer.json",
             "faster-whisper-large-v3-turbo/tokenizer.json", 2710337,
             "297b13372ac43916285644fb9687add3cc62ee2a1adb60da3dc25cc94c1871fd",
             tiers=frozenset({"gpu_ultra"})),
    Artifact("stt", "whisper large-v3-turbo vocab", f"{_HF}/mobiuslabsgmbh/faster-whisper-large-v3-turbo/resolve/main/vocabulary.json",
             "faster-whisper-large-v3-turbo/vocabulary.json", 1068114,
             "c69260f2ab26d659b7c398f9a2b2b48ed0df16c3b47d7326782fd9cba71690c1",
             tiers=frozenset({"gpu_ultra"})),
    # ---- VAD: Silero v5 ONNX (uint8) ----
    Artifact("vad", "silero vad", f"{_HF}/onnx-community/silero-vad/resolve/main/onnx/model_uint8.onnx",
             "silero_vad_int8.onnx", 639335,
             "982c96dc518784fb9d19bc7f56cc8252473b020e4f2099f32049e4ad0b3b43e7"),
    # ---- LLM: Qwen 2.5 1.5B Instruct Q4_K_M (Apache-2.0, ungated) ----
    Artifact("llm", "qwen 2.5 1.5b", f"{_HF}/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf",
             "qwen2.5-1.5b-instruct-q4_k_m.gguf", 1117320736,
             "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e",
             tiers=frozenset({"mid_tier"})),
    Artifact("llm", "qwen 2.5 0.5b", f"{_HF}/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf",
             "qwen2.5-0.5b-instruct-q4_k_m.gguf", 491400032,
             "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db",
             tiers=frozenset({"entry_cpu"})),
    Artifact("llm", "qwen 2.5 3b", f"{_HF}/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/main/qwen2.5-3b-instruct-q4_k_m.gguf",
             "qwen2.5-3b-instruct-q4_k_m.gguf", 2104932768,
             "626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d",
             tiers=frozenset({"gpu_ultra"})),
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
    # ---- Optional non-English TTS: Piper voices (opt-in via `--only tts-extra`) ----
    Artifact("tts-extra", "piper spanish voice", f"{_HF}/rhasspy/piper-voices/resolve/main/es/es_ES/sharvard/medium/es_ES-sharvard-medium.onnx",
             "piper/es_ES-sharvard-medium.onnx", 76753841,
             "234dc4cf0fdb53ccb76b9b2c4d7ef1330364762674c1b78c1b62d8608c528a54"),
    Artifact("tts-extra", "piper spanish config", f"{_HF}/rhasspy/piper-voices/resolve/main/es/es_ES/sharvard/medium/es_ES-sharvard-medium.onnx.json",
             "piper/es_ES-sharvard-medium.onnx.json", 6160,
             "c3d92a576c2fb5ac5120c9feeb6dd09e6577a564e20c75b91981ee1ceb441a90"),
    Artifact("tts-extra", "piper urdu voice", f"{_HF}/rhasspy/piper-voices/resolve/main/ur/ur_PK/fasih/medium/ur_PK-fasih-medium.onnx",
             "piper/ur_PK-fasih-medium.onnx", 64832023,
             "dd90575d8729222b1a90b3fc7137118588f7e3c89c41e4b88dfc8e4194313522"),
    Artifact("tts-extra", "piper urdu config", f"{_HF}/rhasspy/piper-voices/resolve/main/ur/ur_PK/fasih/medium/ur_PK-fasih-medium.onnx.json",
             "piper/ur_PK-fasih-medium.onnx.json", 3237,
             "05709bd87f1b619e4d359a7d731246d09686dc11c3adce23b09ea9faa4fd4a62"),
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


def _manifest_path() -> Path:
    # Resolved per call so an overridden MODELS_DIR keeps its own manifest.
    return MODELS_DIR / "manifest.json"


def _load_manifest() -> dict:
    path = _manifest_path()
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
    return {}


def _save_manifest(data: dict) -> None:
    path = _manifest_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)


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


def required_groups(cfg: Config) -> set[str]:
    """Model groups the active config needs (`aivoice download`, doctor)."""
    groups: set[str] = set()
    if cfg.runtime.mode != "passthrough":
        groups.add("stt")
        if cfg.vad.backend == "silero":
            groups.add("vad")
        if cfg.llm.enabled:
            groups.add("llm")
    if cfg.runtime.mode != "passthrough" and cfg.tts.enabled:
        if cfg.tts.backend == "piper":
            groups.add("tts")
        elif cfg.tts.backend == "kokoro":
            groups.add("kokoro")
    return groups


def select_artifacts(
    *,
    only: str | None = None,
    groups: set[str] | None = None,
    tier: str | None = None,
) -> tuple[Artifact, ...]:
    """The artifacts a download installs and doctor verifies for one tier.

    ``only`` selects one group and ``groups`` several; neither selects every
    group. The hardware tier always filters (an explicit ``tier`` overrides
    detection), so ``--only llm`` on a CPU box still never fetches the GPU-only
    Qwen 3B weights.
    """
    from .hardware import detect_hardware

    if tier is None:
        tier = detect_hardware().tier
    if only is not None:
        wanted: set[str] = {only}
    elif groups is not None:
        wanted = set(groups)
    else:
        wanted = {art.group for art in ARTIFACTS}
    return tuple(
        art
        for art in ARTIFACTS
        if art.group in wanted and (art.tiers is None or tier in art.tiers)
    )


def download_all(
    *,
    only: str | None = None,
    force: bool = False,
    verify: bool = False,
    root: str | Path | None = None,
    tier: str | None = None,
    groups: set[str] | None = None,
    progress_cb=None,
) -> dict:
    """Download the model files this install needs; return the manifest.

    ``aivoice download`` passes the groups its config needs (``groups``); a bare
    call here reads the active config for them, so a Piper config never fetches
    the 354 MB Kokoro backend and ``llm.enabled: false`` never fetches Qwen.
    ``only`` forces one group and ignores ``groups``; a config that needs no
    model files (``runtime.mode: passthrough``) downloads nothing.
    """
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    if only == "chatterbox":
        print("Chatterbox TTS is installed via pip, not downloaded here.")
        print("  pip install chatterbox-tts   (GPU recommended; model auto-downloads on first use)")
        return {}
    if only is None and groups is None:
        groups = required_groups(load_config())
    selected = select_artifacts(only=only, groups=groups, tier=tier)
    if not selected:
        if only is not None:
            known = "|".join(sorted({a.group for a in ARTIFACTS}))
            raise ModelMissingError(f"unknown group {only!r}", hint=f"choose {known}")
        if groups:
            raise ModelMissingError(
                f"no artifacts for groups {sorted(groups)}",
                hint="download one explicitly with --only <group>",
            )
        print("this config needs no model files; nothing to download")
        return {}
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


def verify_models(
    groups: set[str] | None = None, *, tier: str | None = None
) -> list[tuple[str, bool, str]]:
    """Return (file, ok, message) for doctor/selftest.

    Selection comes from ``select_artifacts``, so doctor checks exactly the
    artifacts ``aivoice download`` installs for the same groups and tier and does
    not warn about GPU-only weights on a CPU box.
    """
    out: list[tuple[str, bool, str]] = []
    for art in select_artifacts(groups=groups, tier=tier):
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


def models_present(cfg: Config | None = None, *, tier: str | None = None) -> bool:
    """True when every file a bare `aivoice download` installs is here.

    ``cfg`` supplies the groups (default: the active config) and ``tier`` the
    hardware tier (default: detected), so `aivoice support` does not count the
    GPU-only turbo weights or an unselected backend as required.
    """
    if cfg is None:
        cfg = load_config()
    return all(
        (MODELS_DIR / a.dest).exists()
        for a in select_artifacts(groups=required_groups(cfg), tier=tier)
    )


def disk_free_gb() -> float:
    return shutil.disk_usage(MODELS_DIR if MODELS_DIR.exists() else PROJECT_ROOT).free / 1e9


__all__ = [
    "ARTIFACTS",
    "MODELS_DIR",
    "download_all",
    "download_one",
    "models_present",
    "required_groups",
    "select_artifacts",
    "verify_models",
]
