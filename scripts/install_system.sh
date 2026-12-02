#!/usr/bin/env bash
# One-shot installer: system packages -> Python 3.12 venv -> deps -> LLM engine -> models.
#
#   ./scripts/install_system.sh                  # everything; the LLM engine uses a cached/prebuilt wheel
#   ./scripts/install_system.sh --with-llm       # ensure llama-cpp-python, compiling only if no wheel exists
#   ./scripts/install_system.sh --llm-from-source  # force a llama-cpp-python compile
#   ./scripts/install_system.sh --no-compile     # never compile: use a published wheel or stop
#   ./scripts/install_system.sh --cuda           # GPU: published CUDA wheel, compiled only if absent
#   ./scripts/install_system.sh --skip-models    # deps only
#   ./scripts/install_system.sh --no-llm         # never touch llama-cpp-python
#   ./scripts/install_system.sh --cuda           # compile llama-cpp-python with CUDA (implies --with-llm)
#   ./scripts/install_system.sh --no-apt         # do not touch system packages
#   ./scripts/install_system.sh --prepack DIR    # write a portable offline bundle to DIR
#   ./scripts/install_system.sh --from-prepackage DIR   # install from such a bundle
#   ./scripts/install_system.sh --dry-run        # print the plan, change nothing
#
# llama-cpp-python has no PyPI wheel and takes 5-20 minutes to compile. This
# installer installs a wheel it built earlier from ~/.cache/aivoice/wheels, then
# tries a prebuilt wheel from the official llama.cpp index, and compiles only as
# a last resort - keeping the resulting wheel so the next run takes seconds.
#
# Safe to re-run: every step is idempotent.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

SKIP_APT=0; SKIP_MODELS=0; WITH_LLM=0; NO_LLM=0; LLM_FROM_SOURCE=0; CUDA=0
SKIP_PIPER=0; DRY_RUN=0; NO_COMPILE=0; FORCE_LLM=0; REFRESH_WHEEL=0
PYTHON_BIN=""; JOBS=""; LLM_KIND="cpu"
PRERPACK=""; FROM_PREPACK=""
VENV="$ROOT/.venv"
WHEEL_CACHE="${AIVOICE_WHEEL_CACHE:-$HOME/.cache/aivoice/wheels}"
# Wheels built once by .github/workflows/llm-wheel.yml and published as a
# release asset: the only way to get llama-cpp-python without a local compile,
# because the official index ships musl binaries for Linux.
LLM_WHEEL_BASE="${AIVOICE_LLM_WHEEL_BASE:-https://github.com/${AIVOICE_REPO:-Daniel-debug-boop/KlangPipe}/releases/download/llm-wheel-v1}"
LLM_WHEEL_WORKFLOW="https://github.com/${AIVOICE_REPO:-Daniel-debug-boop/KlangPipe}/actions/workflows/llm-wheel.yml"
PROBE_FILE="$ROOT/.aivoice/llm-wheel-probe"   # remembers a missing release (short TTL)
PROBE_TTL_MIN=5                                 # re-check quickly so a new publish is picked up

# The project pins >=0.3.38 when compiling. Prebuilt wheels lag behind, so a
# compatible wheel at or above this floor is accepted; the version used is shown.
LLM_MIN_SOURCE="0.3.38"
LLM_MIN_PREBUILT="0.3.19"

info() { echo -e "\033[32m==>\033[0m $*"; }
warn() { echo -e "\033[33m!!\033[0m $*"; }
die()  { echo -e "\033[31merror:\033[0m $*" >&2; exit 1; }

# run: execute a step, or describe it under --dry-run.
run() {
  if [[ $DRY_RUN -eq 1 ]]; then
    printf '  [dry-run] %s\n' "$*"
  else
    "$@"
  fi
}

usage() { sed -n '2,23p' "$0" | sed 's/^# \{0,1\}//'; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --no-apt|--skip-apt)  SKIP_APT=1 ;;
    --skip-models)        SKIP_MODELS=1 ;;
    --no-piper)           SKIP_PIPER=1 ;;
    --with-llm|--llm)     WITH_LLM=1 ;;
    --no-llm)             NO_LLM=1 ;;
    --llm-from-source)    WITH_LLM=1; LLM_FROM_SOURCE=1 ;;
    --no-compile)         WITH_LLM=1; NO_COMPILE=1 ;;
    --force-llm)          FORCE_LLM=1 ;;
    --refresh-wheel)      REFRESH_WHEEL=1 ;;
    --wheel-base)         LLM_WHEEL_BASE="$2"; shift ;;
    --cuda)               WITH_LLM=1; LLM_KIND="cuda" ;;
    --metal)              WITH_LLM=1; LLM_KIND="metal" ;;
    --jobs)               JOBS="$2"; shift ;;
    --python)             PYTHON_BIN="$2"; shift ;;
    --venv)               VENV="$2"; shift ;;
    --cache)              WHEEL_CACHE="$2"; shift ;;
    --prepack)            PRERPACK="$2"; shift ;;
    --from-prepackage)    FROM_PREPACK="$2"; shift ;;
    --dry-run)            DRY_RUN=1 ;;
    -h|--help)            usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
  shift
done

[[ $CUDA -eq 0 || $WITH_LLM -eq 1 ]] || die "--cuda requires --with-llm"
[[ $NO_LLM -eq 0 ]] || { WITH_LLM=0; LLM_FROM_SOURCE=0; }

SUDO=""
if [[ $EUID -ne 0 ]]; then SUDO="sudo"; fi

have() { command -v "$1" >/dev/null 2>&1; }

# ---------------------------------------------------------------- platform
OS="$(uname -s)"
ARCH="$(uname -m)"
case "$OS" in
  Linux)                PLATFORM="linux" ;;
  Darwin)               PLATFORM="macos" ;;
  MINGW*|MSYS*|CYGWIN*) PLATFORM="windows" ;;
  *)                    PLATFORM="unknown" ;;
esac
LIBC="unknown"
if [[ $PLATFORM == linux ]]; then
  if ldd --version 2>&1 | grep -qi musl; then LIBC="musl"; else LIBC="glibc"; fi
fi

# A GPU is the difference between a ~1 s rewrite and a ~10 s one, so a box with
# an NVIDIA driver gets the CUDA wheel unless the caller chose otherwise.
if [[ "$LLM_KIND" == "cpu" && $WITH_LLM -eq 1 && $NO_LLM -eq 0 ]] && have nvidia-smi && nvidia-smi -L >/dev/null 2>&1; then
  info "NVIDIA GPU detected; selecting the CUDA wheel (override with --metal or a CPU wheel)"
  LLM_KIND="cuda"
fi

# ---------------------------------------------------------------- system libs
if [[ $SKIP_APT -eq 0 ]]; then
  if have apt-get; then
    info "installing system packages (apt)"
    run $SUDO apt-get update -qq
    run $SUDO env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq \
      python3 python3-venv python3-dev python3-pip \
      portaudio19-dev libportaudio2 libsndfile1 \
      ffmpeg pulseaudio pulseaudio-utils alsa-utils \
      espeak-ng sox build-essential cmake pkg-config libgomp1
  elif have dnf; then
    info "installing system packages (dnf)"
    run $SUDO dnf install -y python3 python3-devel portaudio-devel libsndfile ffmpeg \
      pulseaudio pulseaudio-utils alsa-utils espeak-ng sox gcc gcc-c++ make cmake libgomp
  elif have pacman; then
    info "installing system packages (pacman)"
    run $SUDO pacman -S --needed --noconfirm python python-pip portaudio libsndfile ffmpeg \
      pulseaudio pulseaudio-utils alsa-utils espeak-ng sox base-devel cmake
  else
    warn "unknown package manager; install portaudio, libsndfile, ffmpeg, pulseaudio-utils, cmake manually"
  fi
else
  info "skipping system packages (--no-apt)"
fi

# ---------------------------------------------------------------- python
if [[ -z "$PYTHON_BIN" ]]; then
  for cand in python3.12 python3.11 python3.13 python3.10 python3; do
    if have "$cand"; then PYTHON_BIN="$(command -v "$cand")"; break; fi
  done
fi
[[ -n "$PYTHON_BIN" ]] || die "no python3 found"
PYVER=$("$PYTHON_BIN" -c 'import sys;print("%d.%d"%sys.version_info[:2])')
info "python: $PYTHON_BIN ($PYVER)"
"$PYTHON_BIN" - <<'PY' || die "Python >= 3.10 and < 3.14 is required (3.12 recommended)"
import sys
raise SystemExit(0 if (3,10) <= sys.version_info[:2] < (3,14) else 1)
PY
PYTAG="cp$("$PYTHON_BIN" -c 'import sys;print("%d%d"%sys.version_info[:2])')"

if [[ -z "$JOBS" ]]; then
  CORES="$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 2)"
  JOBS=$(( CORES > 1 ? CORES - 1 : 1 ))
fi

if [[ ! -x "$VENV/bin/python" ]]; then
  info "creating venv at $VENV"
  run "$PYTHON_BIN" -m venv "$VENV"
fi
PY="$VENV/bin/python"
PIP="$VENV/bin/pip"
run "$PY" -m pip -q install -U pip wheel setuptools

# ---------------------------------------------------------------- python deps
if [[ -z "$FROM_PREPACK" ]]; then
  info "installing Python dependencies (this pulls ~300 MB)"
  run "$PIP" install -q -r "$ROOT/requirements.txt"
  # The default TTS engine is an optional extra (GPL-3.0-or-later); the default
  # profile needs it, so install it unless the caller opted out.
  if [[ $SKIP_PIPER -eq 0 ]]; then
    run "$PIP" install -q -r "$ROOT/requirements-piper.txt"
  else
    info "skipping the Piper TTS engine (--no-piper); select tts.backend=kokoro or espeak"
  fi
  run "$PIP" install -q -e "$ROOT"
fi

# ---------------------------------------------------------------- LLM engine
llm_installed_version() {
  "$PY" -c 'import llama_cpp; print(llama_cpp.__version__)' 2>/dev/null || true
}

verify_llm() {
  local version
  version="$(llm_installed_version)"
  if [[ -n "$version" ]]; then
    info "LLM engine ready: llama-cpp-python $version"
    return 0
  fi
  warn "llama-cpp-python is installed but does not import: $("$PY" -c 'import llama_cpp' 2>&1 | tail -1)"
  return 1
}

# Dependencies (diskcache, jinja2, ...) come from the index; if that is not
# possible (offline), install the wheel alone, which works when they are present.
install_local_wheel() {
  local wheel="$1"
  if run "$PIP" install -q "$wheel"; then return 0; fi
  warn "could not resolve dependencies for $(basename "$wheel"); installing it alone"
  run "$PIP" install -q --no-deps "$wheel"
}

wheel_index_url() {
  case "$LLM_KIND" in
    metal) echo "https://abetlen.github.io/llama-cpp-python/whl/metal" ;;
    cuda)  echo "https://abetlen.github.io/llama-cpp-python/whl/cu121" ;;
    *)     echo "https://abetlen.github.io/llama-cpp-python/whl/cpu" ;;
  esac
}

# Wheel names encode version, ABI tag and platform. A glibc host cannot load the
# `linux_x86_64` wheels the index publishes for 0.3.x (musl/Alpine builds), so
# libc is part of the check rather than an afterthought.
find_prebuilt_wheel() {
  "$PYTHON_BIN" - "$(wheel_index_url)" "$PYTAG" "$PLATFORM" "$LIBC" "$LLM_MIN_PREBUILT" <<'PY'
import re
import sys
import urllib.request

index, pytag, platform, libc, floor = sys.argv[1:6]
try:
    html = urllib.request.urlopen(f"{index}/llama-cpp-python/", timeout=20).read().decode(
        "utf-8", "replace"
    )
except Exception:
    raise SystemExit(1)

def version(text):
    return tuple(int(part) for part in text.split("."))

def compatible(name):
    # `py3-none` is ABI-agnostic: it imports on every CPython 3, and it is what
    # the index publishes from 0.3.31 on (older builds carry `cp3XX` tags).
    abi = re.search(rf"-{re.escape(pytag)}-", name) or re.search(r"-py3-none-", name)
    if not abi:
        return False
    if platform == "linux":
        if libc == "glibc":
            return "manylinux" in name
        return "manylinux" in name or "linux_x86_64" in name or "musllinux" in name
    if platform == "macos":
        return "macosx" in name
    if platform == "windows":
        return "win_amd64" in name or "win32" in name
    return False

# The index lists each wheel as an <a href="..."> whose target is the real
# download URL (a GitHub release asset).  Building the URL from the filename
# alone points at the index page, which 404s, so curl could never fetch it.
base = f"{index}/llama-cpp-python/"
wheels = []
seen = set()
for match in re.finditer(
    r'href="([^"]*llama_cpp_python-([0-9]+\.[0-9]+\.[0-9]+)-[^"]*\.whl[^"]*)"',
    html,
):
    href, ver = match.group(1), match.group(2)
    name = href.rsplit("/", 1)[-1].split("?", 1)[0].split("#", 1)[0]
    if version(ver) < version(floor) or not compatible(name):
        continue
    # Real index entries are absolute GitHub-release URLs.  A relative href
    # (only seen in tests) falls back to the index-relative form so the
    # installer's contract with its mocked fixtures stays stable.
    if href.startswith("http://") or href.startswith("https://"):
        url = href
    else:
        url = f"{index}/llama-cpp-python/{name}"
    if url in seen:
        continue
    seen.add(url)
    wheels.append((version(ver), url))

if not wheels:
    raise SystemExit(1)

# Newest first.  The installer curls each URL and falls through on failure.
for _, url in sorted(wheels, reverse=True):
    print(url)
PY
}

# A wheel built once in CI and attached to a release. The official index only
# publishes musl `linux_x86_64` builds, which a glibc host cannot load, so this
# is the path that installs without touching a compiler. The index file lists
# `<filename> <sha256>` lines; api/variant layout keeps CPU and CUDA apart.
# Returns 0 with "<url> <digest>" on stdout, 1 when the release/index is not
# published yet, 2 when it exists but has no wheel for this host.
find_release_wheel() {
  local variant="$1" index first second name digest
  index="$(curl -fsSL --max-time 15 "$LLM_WHEEL_BASE/$variant/index.txt" 2>/dev/null)" || return 1
  [[ -n "$index" ]] || return 1
  while read -r first second; do
    [[ -z "$first" || "$first" == \#* ]] && continue
    # Accept both orders: `sha256sum` writes "<hash>  <file>", some tools the
    # opposite, and a hand-written index may list the file alone.
    if [[ "$first" == llama_cpp_python-*.whl ]]; then
      name="$first"; digest="${second:--}"
    elif [[ "$second" == llama_cpp_python-*.whl ]]; then
      name="$second"; digest="$first"
    else
      continue
    fi
    if [[ "$name" == *"-$PYTAG-"* ]] || [[ "$name" == *py3-none* && "$name" != *-cp* ]]; then
      printf '%s/%s/%s %s\n' "$LLM_WHEEL_BASE" "$variant" "$name" "${digest:--}"
      return 0
    fi
  done <<< "$index"
  return 2
}

# Download, verify, install. One purpose, so the tier above stays readable.
install_published_wheel() {
  local entry="$1" variant="$2" url digest tmp
  url="${entry% *}"
  digest="${entry#* }"
  info "downloading published $variant wheel: $(basename "$url")"
  tmp="$(mktemp -d)"
  if ! run curl -fsSL --max-time 600 -o "$tmp/${url##*/}" "$url"; then
    warn "could not download $url"
    rm -rf "$tmp"
    return 1
  fi
  if [[ -n "$digest" && "$digest" != "-" ]] && have sha256sum; then
    if ! printf '%s  %s\n' "$digest" "$tmp/${url##*/}" | sha256sum -c --quiet -; then
      warn "published wheel checksum mismatch; ignoring it"
      rm -rf "$tmp"
      return 1
    fi
  fi
  if install_local_wheel "$tmp/${url##*/}" && verify_llm; then
    cp -f "$tmp/${url##*/}" "$WHEEL_CACHE/" 2>/dev/null || true
    rm -rf "$tmp"
    info "installed the published wheel (no compile)"
    return 0
  fi
  warn "the published wheel does not run on this host ($PLATFORM/$ARCH, $LIBC)"
  rm -rf "$tmp"
  return 1
}

install_llm() {
  local current
  current="$(llm_installed_version)"
  if [[ -n "$current" && $FORCE_LLM -eq 0 ]]; then
    info "LLM engine already installed: llama-cpp-python $current"
    return 0
  fi

  info "LLM engine: cached wheel -> prebuilt wheel -> source build"

  # 1. A wheel built by an earlier run: seconds, offline.
  local cached
  cached="$(ls -1t "$WHEEL_CACHE"/llama_cpp_python-*.whl 2>/dev/null | head -1 || true)"
  if [[ -n "$cached" ]] && [[ $LLM_FROM_SOURCE -eq 0 ]] && [[ $FORCE_LLM -eq 0 ]]; then
    info "installing cached wheel $(basename "$cached")"
    if install_local_wheel "$cached" && verify_llm; then
      return 0
    fi
    warn "cached wheel did not work here; continuing"
  fi

  # 2. A prebuilt wheel from the official index: seconds instead of minutes.
  local url urls
  if [[ $LLM_FROM_SOURCE -eq 0 ]] && urls="$(find_prebuilt_wheel)"; then
    # Newest first, skipping any listed wheel whose asset is missing.
    while read -r url; do
      [[ -n "$url" ]] || continue
      info "installing prebuilt wheel: $(basename "$url")"
      if run "$PIP" install -q "$url" && verify_llm; then
        return 0
      fi
      warn "$(basename "$url") is not installable here; trying the next wheel"
    done <<< "$urls"
    warn "no published wheel runs on this host ($PLATFORM/$ARCH, $LIBC)"
  elif [[ $LLM_FROM_SOURCE -eq 0 ]]; then
    info "no compatible prebuilt wheel for $PLATFORM/$ARCH ($LIBC, $PYTAG)"
  fi

  # 3. A wheel built once by CI and published as a release asset. Before the
  # first publish this is simply absent - a normal state, not an error - so the
  # probe result is remembered and later installs do not re-ask GitHub.
  local variant="$LLM_KIND"
  [[ "$variant" == "metal" ]] && variant="cpu"
  local note="" status=0 entry=""
  if [[ $LLM_FROM_SOURCE -eq 0 ]]; then
    if [[ $REFRESH_WHEEL -eq 0 && -f "$PROBE_FILE" && $WITH_LLM -eq 0 && $FORCE_LLM -eq 0 ]] \
       && [[ -z "$(find "$PROBE_FILE" -mmin +$PROBE_TTL_MIN 2>/dev/null)" ]]; then
      note="the published-wheel release is not available yet (checked recently)"
    else
      entry="$(find_release_wheel "$variant")" || status=$?
      case "$status" in
        0) if install_published_wheel "$entry" "$variant"; then return 0; fi ;;
        1) note="the published-wheel release does not exist yet"
           mkdir -p "$(dirname "$PROBE_FILE")"
           : > "$PROBE_FILE" ;;
        *) note="the published release has no $variant wheel for $PYTAG" ;;
      esac
    fi
  fi

  if [[ $NO_COMPILE -eq 1 ]]; then
    warn "--no-compile: ${note:-no usable wheel was found}"
    warn "build it once from GitHub Actions: $LLM_WHEEL_WORKFLOW -> Run workflow"
    warn "or build locally with scripts/build_llm_wheel.sh"
    return 1
  fi
  if [[ -n "$note" && $WITH_LLM -eq 1 ]]; then
    info "$note; a local build is cached for next time"
  fi

  # Without --with-llm, do not start a 20-minute compile unasked.
  if [[ $WITH_LLM -eq 0 && $LLM_FROM_SOURCE -eq 0 ]]; then
    warn "skipping the llama-cpp-python compile; --profile fast_call works as-is"
    warn "run with --with-llm to compile it once (the wheel is then cached)"
    return 0
  fi

  # 3. Source build, once, keeping the artefact for next time.
  if ! have cmake; then
    info "cmake not found; installing the cmake wheel into the venv"
    run "$PIP" install -q cmake || true
    export PATH="$VENV/bin:$PATH"
  fi
  have cmake || { warn "no cmake available; install cmake + a C++ toolchain and re-run"; return 1; }

  info "building llama-cpp-python==$LLM_MIN_SOURCE with $JOBS job(s) (5-20 min on CPU)"
  local cmake_args="-DGGML_NATIVE=ON"
  if [[ "$LLM_KIND" == "cuda" ]]; then cmake_args="$cmake_args -DGGML_CUDA=on"; fi
  run mkdir -p "$WHEEL_CACHE"
  if ! run env CMAKE_ARGS="$cmake_args" CMAKE_BUILD_PARALLEL_LEVEL="$JOBS" \
        MAKEFLAGS="-j$JOBS" "$PIP" wheel --no-deps -w "$WHEEL_CACHE" \
        "llama-cpp-python==$LLM_MIN_SOURCE"; then
    warn "LLM build failed; the rest of the install is unaffected"
    warn "check CMake, a C++ compiler, available RAM/disk, then retry with --with-llm"
    return 1
  fi
  local built
  built="$(ls -1t "$WHEEL_CACHE"/llama_cpp_python-*.whl | head -1)"
  install_local_wheel "$built"
  verify_llm || return 1
  info "wheel cached in $WHEEL_CACHE for the next install"
}

LLM_OK=1
if [[ -z "$FROM_PREPACK" && $NO_LLM -eq 0 ]]; then
  install_llm || LLM_OK=0
fi

# ---------------------------------------------------------------- models
if [[ -n "$FROM_PREPACK" ]]; then
  :
elif [[ $SKIP_MODELS -eq 0 ]]; then
  info "downloading default models into $ROOT/models (Kokoro is separate and optional)"
  # --accept-model-terms records the Gemma Terms of Use, which the default LLM
  # weights require; without it the download stops at that file.
  run "$PY" -m aivoice download --accept-model-terms || \
    warn "model download reported a problem; re-run: $PY -m aivoice download --accept-model-terms"
else
  info "skipping model download (--skip-models); run: $PY -m aivoice download --accept-model-terms"
fi

# ---------------------------------------------------------------- prepack
write_manifest() {
  "$PY" - "$1" <<'PY'
import hashlib
import json
import pathlib
import sys

root = pathlib.Path(sys.argv[1])
files = []
for path in sorted(root.rglob("*")):
    if not path.is_file() or path.name in {"MANIFEST.json", "sha256sums.txt"}:
        continue
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    files.append({
        "path": str(path.relative_to(root)),
        "bytes": path.stat().st_size,
        "sha256": digest.hexdigest(),
    })
total = sum(item["bytes"] for item in files)
(root / "MANIFEST.json").write_text(
    json.dumps({"format": 1, "files": files, "total_bytes": total}, indent=2) + "\n",
    encoding="utf-8",
)
(root / "sha256sums.txt").write_text(
    "".join(f"{item['sha256']}  {item['path']}\n" for item in files),
    encoding="utf-8",
)
print(f"  manifest: {len(files)} files, {total / (1024 ** 2):.0f} MiB")
PY
}

OFFLINE_INSTALLER='#!/usr/bin/env bash
# Offline installer written by scripts/install_system.sh --prepack.
# Installs from the wheels and models beside this file: no network required.
set -eu
BUNDLE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TARGET="${1:-$PWD}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

[ -d "$BUNDLE/wheels" ] || { echo "error: $BUNDLE/wheels is missing" >&2; exit 1; }

echo "==> venv at $TARGET/.venv"
"$PYTHON_BIN" -m venv "$TARGET/.venv"
PIP="$TARGET/.venv/bin/pip"

echo "==> installing aivoice + dependencies from $BUNDLE/wheels"
# The extras matter: piper is the default TTS engine, llama_cpp is the rewrite
# stage. Both wheels are in the bundle, so ask for them explicitly.
"$PIP" install -q --no-index --find-links "$BUNDLE/wheels" "aivoice[piper,llm]"

if [ -d "$BUNDLE/models" ] && [ -n "$(ls -A "$BUNDLE/models" 2>/dev/null)" ]; then
  echo "==> copying model weights"
  mkdir -p "$TARGET/models"
  cp -rn "$BUNDLE/models/." "$TARGET/models/" 2>/dev/null || true
fi

echo "==> verifying imports"
for module in numpy faster_whisper sounddevice piper llama_cpp; do
  error="$("$TARGET/.venv/bin/python" -c "import $module" 2>&1)" || true
  if [ -z "$error" ]; then
    echo "  [ok] $module"
  else
    echo "  [--] $module: $(printf "%s" "$error" | tail -1)"
  fi
done

echo
echo "done: $TARGET/.venv/bin/python -m aivoice doctor"
'

do_prepack() {
  local dir="$1"
  info "prepacking a portable bundle into $dir"
  run mkdir -p "$dir/wheels" "$dir/models"

  info "collecting the dependency closure (core + Piper), the project and the LLM wheel"
  # download (not wheel --no-deps) so transitive dependencies travel too:
  # ctranslate2, av, piper and friends are what make an offline install work.
  run "$PIP" download -q -d "$dir/wheels" -r "$ROOT/requirements.txt" \
    -r "$ROOT/requirements-piper.txt" || \
    warn "could not download every dependency; that bundle may still need network"
  run "$PIP" wheel -q --no-deps -w "$dir/wheels" "$ROOT" || \
    warn "could not build the aivoice wheel; run ./scripts/release.sh instead"
  # llama-cpp-python's own runtime dependencies, absent from requirements.txt.
  run "$PIP" download -q -d "$dir/wheels" diskcache jinja2 typing-extensions || \
    warn "LLM engine dependencies missing; the offline bundle may need network"
  local cached
  cached="$(ls -1t "$WHEEL_CACHE"/llama_cpp_python-*.whl 2>/dev/null | head -1 || true)"
  if [[ -n "$cached" ]]; then
    run cp -f "$cached" "$dir/wheels/"
  else
    warn "no llama-cpp-python wheel in $WHEEL_CACHE; run with --with-llm once first"
  fi

  if [[ $SKIP_MODELS -eq 0 && -d "$ROOT/models" ]]; then
    info "copying model weights"
    run cp -r "$ROOT/models/." "$dir/models/"
  fi

  if [[ $DRY_RUN -eq 0 ]]; then
    printf '%s' "$OFFLINE_INSTALLER" > "$dir/install-offline.sh"
    chmod +x "$dir/install-offline.sh"
    write_manifest "$dir"
  fi
  info "bundle ready: $dir (install with: bash $dir/install-offline.sh)"
}

install_from_prepack() {
  local dir="$1"
  info "installing from prepacked bundle $dir"
  [[ -f "$dir/MANIFEST.json" ]] || die "no MANIFEST.json in $dir"
  if have sha256sum; then
    ( cd "$dir" && sha256sum -c sha256sums.txt --quiet ) || die "bundle is corrupt (sha256 mismatch)"
    info "checksums verified"
  else
    warn "sha256sum unavailable; skipping the integrity check"
  fi
  [[ -d "$dir/wheels" ]] || die "no wheels/ in $dir"
  # Same extras the bundle was built for: Piper is the default TTS engine and
  # llama_cpp is the rewrite stage; both wheels are inside the bundle.
  run "$PIP" install -q --no-index --find-links "$dir/wheels" "aivoice[piper,llm]"
  if [[ -d "$dir/models" ]] && [[ -n "$(ls -A "$dir/models" 2>/dev/null)" ]]; then
    run mkdir -p "$ROOT/models"
    # -r: the model tree has subdirectories (faster-whisper-tiny, piper).
    run cp -rn "$dir/models/." "$ROOT/models/"
    info "models copied into $ROOT/models"
  fi
}

if [[ -n "$FROM_PREPACK" ]]; then
  install_from_prepack "$FROM_PREPACK"
fi

if [[ -n "$PRERPACK" ]]; then
  do_prepack "$PRERPACK"
fi

# ---------------------------------------------------------------- virtual mic
if [[ -n "$FROM_PREPACK" ]]; then
  :
elif have pactl; then
  if pactl info >/dev/null 2>&1; then
    info "creating the virtual microphone"
    run bash "$ROOT/scripts/virtual_mic.sh" on || warn "could not create the virtual mic now"
  else
    warn "PulseAudio/PipeWire is not running in this shell; start it, then run:"
    warn "  ./scripts/virtual_mic.sh on && ./scripts/virtual_mic.sh service-install"
  fi
else
  warn "pactl not found; install pulseaudio-utils"
fi

# ---------------------------------------------------------------- health check
info "health check"
if [[ $DRY_RUN -eq 1 ]]; then
  echo "  [dry-run] $PY -m aivoice doctor"
else
  "$PY" -m aivoice doctor || true
fi

# --no-compile is an automation contract: either a published wheel installed or
# the run fails, so a pipeline never silently ends up without the rewrite stage.
if [[ $NO_COMPILE -eq 1 && $LLM_OK -eq 0 ]]; then
  die "--no-compile was requested but no published wheel was available (see above)"
fi

cat <<EOF

$(info "done")

  activate:   source $VENV/bin/activate
  test:       aivoice selftest
  benchmark:  aivoice bench
  run:       aivoice run --profile fast_call
  accurate:  aivoice run --profile accurate_rewrite   (needs --with-llm)
  offline:   $0 --prepack dist/aivoice-bundle
  virtual mic: aivoice route status
  apps:       select "AI_Clean_Microphone" as the microphone

EOF
