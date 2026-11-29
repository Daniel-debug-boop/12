#!/usr/bin/env bash
# One-shot installer: system packages -> Python 3.12 venv -> deps -> models.
#
#   ./scripts/install_system.sh                 # CPU, default fast-path dependencies
#   ./scripts/install_system.sh --skip-models   # deps only
#   ./scripts/install_system.sh --with-llm      # opt into the llama.cpp source build
#   ./scripts/install_system.sh --with-llm --cuda
#
# Safe to re-run: every step is idempotent.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

SKIP_APT=0; SKIP_MODELS=0; WITH_LLM=0; CUDA=0; PYTHON_BIN=""; SKIP_PIPER=0
VENV="$ROOT/.venv"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --no-apt|--skip-apt) SKIP_APT=1 ;;
    --skip-models)       SKIP_MODELS=1 ;;
    --no-piper)          SKIP_PIPER=1 ;;
    --with-llm)          WITH_LLM=1 ;;
    --cuda)              CUDA=1 ;;
    --python)            PYTHON_BIN="$2"; shift ;;
    --venv)              VENV="$2"; shift ;;
    -h|--help) sed -n '2,10p' "$0"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
  shift
done

SUDO=""
if [[ $EUID -ne 0 ]]; then SUDO="sudo"; fi
info() { echo -e "\033[32m==>\033[0m $*"; }
warn() { echo -e "\033[33m!!\033[0m $*"; }
die()  { echo -e "\033[31merror:\033[0m $*" >&2; exit 1; }
[[ $CUDA -eq 0 || $WITH_LLM -eq 1 ]] || die "--cuda requires --with-llm"

# ---------------------------------------------------------------- system libs
if [[ $SKIP_APT -eq 0 ]]; then
  if command -v apt-get >/dev/null 2>&1; then
    info "installing system packages (apt)"
    $SUDO apt-get update -qq
    $SUDO DEBIAN_FRONTEND=noninteractive apt-get install -y -qq \
      python3 python3-venv python3-dev python3-pip \
      portaudio19-dev libportaudio2 libsndfile1 \
      ffmpeg pulseaudio pulseaudio-utils alsa-utils \
      espeak-ng sox build-essential cmake pkg-config
  elif command -v dnf >/dev/null 2>&1; then
    info "installing system packages (dnf)"
    $SUDO dnf install -y python3 python3-devel portaudio-devel libsndfile ffmpeg \
      pulseaudio pulseaudio-utils alsa-utils espeak-ng sox gcc gcc-c++ make cmake
  elif command -v pacman >/dev/null 2>&1; then
    info "installing system packages (pacman)"
    $SUDO pacman -S --needed --noconfirm python python-pip portaudio libsndfile ffmpeg \
      pulseaudio pulseaudio-utils alsa-utils espeak-ng sox base-devel cmake
  else
    warn "unknown package manager; install portaudio, libsndfile, ffmpeg, pulseaudio-utils, cmake manually"
  fi
else
  info "skipping system packages (--no-apt)"
fi

# ---------------------------------------------------------------- python
if [[ -z "$PYTHON_BIN" ]]; then
  for cand in python3.12 python3.11 python3.10 python3; do
    if command -v "$cand" >/dev/null 2>&1; then PYTHON_BIN="$(command -v "$cand")"; break; fi
  done
fi
[[ -n "$PYTHON_BIN" ]] || die "no python3 found"
PYVER=$("$PYTHON_BIN" -c 'import sys;print("%d.%d"%sys.version_info[:2])')
info "python: $PYTHON_BIN ($PYVER)"
"$PYTHON_BIN" - <<'PY' || die "Python >= 3.10 and < 3.14 is required (3.12 recommended)"
import sys
raise SystemExit(0 if (3,10) <= sys.version_info[:2] < (3,14) else 1)
PY

if [[ ! -x "$VENV/bin/python" ]]; then
  info "creating venv at $VENV"
  "$PYTHON_BIN" -m venv "$VENV"
fi
"$VENV/bin/python" -m pip -q install -U pip wheel setuptools

# ---------------------------------------------------------------- python deps
info "installing Python dependencies (this pulls ~300 MB)"
"$VENV/bin/pip" install -q -r "$ROOT/requirements.txt"
# The default TTS engine is an optional extra (GPL-3.0-or-later); the default
# profile needs it, so install it unless the caller opted out.
if [[ $SKIP_PIPER -eq 0 ]]; then
  "$VENV/bin/pip" install -q -r "$ROOT/requirements-piper.txt"
else
  info "skipping the Piper TTS engine (--no-piper); select tts.backend=kokoro or espeak"
fi
"$VENV/bin/pip" install -q -e "$ROOT"

# llama-cpp-python has no recent Gemma-compatible PyPI wheel and can take
# 5-20 minutes to compile on CPU. Keep this optional and explicit.
if [[ $WITH_LLM -eq 1 ]]; then
  if ! "$VENV/bin/python" -c "import llama_cpp" >/dev/null 2>&1; then
    info "building optional llama-cpp-python 0.3.38 (5-20 min on CPU)"
    CMAKE_ARGS="-DGGML_NATIVE=ON"
    if [[ $CUDA -eq 1 ]]; then
      info "CUDA requested: -DGGML_CUDA=on"
      CMAKE_ARGS="$CMAKE_ARGS -DGGML_CUDA=on"
    fi
    export CMAKE_ARGS
    export MAKEFLAGS="-j$(nproc)"
    export CMAKE_BUILD_PARALLEL_LEVEL="$(nproc)"
    if ! "$VENV/bin/pip" install --no-cache-dir "llama-cpp-python==0.3.38"; then
      warn "optional LLM build failed; use --profile fast_call or --mode passthrough"
      warn "check CMake, a C++ compiler, available RAM/disk, then retry with --with-llm"
    fi
  fi
else
  info "skipping optional llama-cpp-python source build; use --with-llm for accurate-rewrite"
fi

# ---------------------------------------------------------------- models
if [[ $SKIP_MODELS -eq 0 ]]; then
  info "downloading default models into $ROOT/models (Kokoro is separate and optional)"
  "$VENV/bin/python" -m aivoice download
else
  info "skipping model download (--skip-models); run: .venv/bin/python -m aivoice download"
fi

# ---------------------------------------------------------------- virtual mic
if command -v pactl >/dev/null 2>&1; then
  if pactl info >/dev/null 2>&1; then
    info "creating the virtual microphone"
    bash "$ROOT/scripts/virtual_mic.sh" on || warn "could not create the virtual mic now"
  else
    warn "PulseAudio/PipeWire is not running in this shell; start it, then run:"
    warn "  ./scripts/virtual_mic.sh on && ./scripts/virtual_mic.sh service-install"
  fi
else
  warn "pactl not found; install pulseaudio-utils"
fi

# ---------------------------------------------------------------- health check
info "health check"
"$VENV/bin/python" -m aivoice doctor || true

cat <<EOF

$(info "done")

  activate:   source $VENV/bin/activate
  test:       aivoice selftest
  benchmark:  aivoice bench
  run:       aivoice run --profile fast_call
  accurate:  ./scripts/install_system.sh --with-llm, then aivoice run --profile accurate_rewrite
  virtual mic: aivoice route status
  apps:       select "AI_Clean_Microphone" as the microphone

EOF
