#!/usr/bin/env bash
# AIVoice installer for a normal Linux desktop user.
#
#   bash scripts/install.sh          # detect, install, create the launcher
#   bash scripts/install.sh --check  # only report what is missing (exit 2 if so)
#   bash scripts/install.sh --dry-run
#   bash scripts/install.sh --uninstall  # remove the install (data root is kept)
#
#   bash scripts/install.sh --license-mode mit   # no GPL engine (see docs/LEGAL.md)
#
# It installs into $PREFIX (default ~/.local) with a private virtualenv, so no
# sudo is needed for the Python part. System packages cannot be installed
# without root; when something is missing the script prints the exact command
# for this distribution and stops before anything is half-installed.
#
# A distro package / AppImage / Flatpak is not provided yet: this script is the
# supported install path (see docs/SETUP.md).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PREFIX="${AIVOICE_PREFIX:-$HOME/.local}"
VENV="${AIVOICE_VENV:-}"
VENV_EXPLICIT=0
PYTHON_BIN="${AIVOICE_PYTHON:-}"
SIMULATE=0; CHECK_ONLY=0; DRY_RUN=0; SKIP_SYSTEM=0; SKIP_DEPS=0; WITH_PIPER=1; ASSUME_YES=0
LICENSE_MODE=auto
UNINSTALL=0
MISSING=0
MISSING_LIST=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --prefix)             PREFIX="${2:?--prefix needs a directory}"; shift ;;
    --prefix=*)           PREFIX="${1#*=}" ;;
    --venv)               VENV="${2:?--venv needs a directory}"; VENV_EXPLICIT=1; shift ;;
    --venv=*)             VENV="${1#*=}"; VENV_EXPLICIT=1 ;;
    --python)             PYTHON_BIN="${2:?--python needs a path}"; shift ;;
    --python=*)           PYTHON_BIN="${1#*=}" ;;
    --check|--check-only) CHECK_ONLY=1 ;;
    --simulate|--headless) SIMULATE=1 ;;
    --dry-run)            DRY_RUN=1 ;;
    --skip-system-deps)   SKIP_SYSTEM=1 ;;
    --skip-deps)          SKIP_DEPS=1 ;;
    --no-piper)           WITH_PIPER=0 ;;
    --license-mode)       LICENSE_MODE="${2:?--license-mode needs gpl|mit|auto}"; shift ;;
    --license-mode=*)     LICENSE_MODE="${1#*=}" ;;
    --yes|-y)             ASSUME_YES=1 ;;
    --uninstall)          UNINSTALL=1 ;;
    -h|--help)            sed -n '2,20p' "$0"; exit 0 ;;
    *) echo "install.sh: unknown option: $1" >&2; exit 2 ;;
  esac
  shift
done

# --prefix may come after the defaults were set, so resolve the venv last.
if [[ $VENV_EXPLICIT -eq 0 ]]; then
  VENV="$PREFIX/lib/aivoice/venv"
fi

# The licence mode decides whether the GPL engine is installed at all. It is a
# property of the dependency set, so it is chosen here and recorded in the
# install manifest instead of being left to a README paragraph.
case "$LICENSE_MODE" in
  auto) ;;
  gpl)  WITH_PIPER=1 ;;
  mit)  WITH_PIPER=0 ;;
  *) echo "install.sh: --license-mode must be gpl, mit or auto (got: $LICENSE_MODE)" >&2
     exit 2 ;;
esac
if [[ $WITH_PIPER -eq 1 ]]; then LICENSE_MODE=gpl; else LICENSE_MODE=mit; fi

info() { printf '\033[32m==>\033[0m %s\n' "$*"; }

# Uninstall needs no Python, no audio and no network: remove exactly what this
# script creates, and leave the data root (config, models, consent ledger).
if [[ $UNINSTALL -eq 1 ]]; then
  did=0
  for target in "$PREFIX/bin/aivoice" "$PREFIX/share/aivoice"; do
    if [[ -e $target ]]; then rm -rf -- "$target"; info "removed $target"; did=1; fi
  done
  if [[ -e $VENV ]]; then rm -rf -- "$VENV"; info "removed $VENV"; did=1; fi
  rmdir -- "$PREFIX/lib/aivoice" 2>/dev/null || true
  if [[ $did -eq 1 ]]; then info "uninstalled AIVoice from $PREFIX"
  else info "nothing to uninstall at $PREFIX"; fi
  echo "  your data root (config, models, consent records) was left untouched."
  exit 0
fi
warn() { printf '\033[33m!!\033[0m %s\n' "$*" >&2; }
die()  { printf '\033[31merror:\033[0m %s\n' "$*" >&2; exit 1; }
have() { command -v "$1" >/dev/null 2>&1; }

pkg_hint() {
  local pkgs="$*"
  if have apt-get; then echo "sudo apt update && sudo apt install -y $pkgs"
  elif have dnf; then echo "sudo dnf install -y $pkgs"
  elif have pacman; then echo "sudo pacman -S --needed $pkgs"
  elif have zypper; then echo "sudo zypper install -y $pkgs"
  else echo "install these packages with your package manager: $pkgs"; fi
}

# check_tool <binary> <package hint> <why>
check_tool() {
  local bin="$1" pkg="$2" why="$3"
  if have "$bin"; then
    printf '  [ ok ] %-12s %s\n' "$bin" "$(command -v "$bin")"
  elif [[ $SIMULATE -eq 1 ]]; then
    printf '  [sim ] %-12s assumed present (--simulate)\n' "$bin"
  else
    printf '  [MISS] %-12s %s\n' "$bin" "$why"
    MISSING=1; MISSING_LIST+=("$pkg")
  fi
}

info "checking system prerequisites"
check_tool pactl "pulseaudio-utils" "needed for the virtual microphone"
check_tool ffmpeg "ffmpeg" "needed for audio format conversion"

# A reachable audio server is what the pipeline actually talks to.
if [[ $SIMULATE -eq 1 ]]; then
  printf '  [sim ] %-12s assumed running (--simulate)\n' "audio server"
elif have pactl && pactl info >/dev/null 2>&1; then
  printf '  [ ok ] %-12s reachable\n' "audio server"
else
  printf '  [MISS] %-12s not reachable; start PipeWire or PulseAudio first\n' "audio server"
  MISSING=1; MISSING_LIST+=("pulseaudio")
fi

# PortAudio is what sounddevice links against.
if [[ $SIMULATE -eq 1 ]]; then
  printf '  [sim ] %-12s assumed present (--simulate)\n' "portaudio"
elif { ldconfig -p 2>/dev/null | grep -q libportaudio; } || pkg-config --exists portaudio-2.0 2>/dev/null; then
  printf '  [ ok ] %-12s found\n' "portaudio"
else
  printf '  [MISS] %-12s required by the Python audio backend\n' "portaudio"
  MISSING=1; MISSING_LIST+=("portaudio19-dev" "libportaudio2")
fi

# Python 3.10-3.13.
if [[ -z "$PYTHON_BIN" ]]; then
  for candidate in python3.12 python3.11 python3.13 python3.10 python3; do
    if have "$candidate"; then PYTHON_BIN="$(command -v "$candidate")"; break; fi
  done
fi
if [[ -z "$PYTHON_BIN" ]]; then
  printf '  [MISS] %-12s Python 3.10-3.13 is required\n' "python3"
  MISSING=1; MISSING_LIST+=("python3" "python3-venv")
else
  if "$PYTHON_BIN" - <<'PY'
import sys
raise SystemExit(0 if (3, 10) <= sys.version_info[:2] < (3, 14) else 1)
PY
  then
    printf '  [ ok ] %-12s %s (%s)\n' "python3" "$PYTHON_BIN" "$("$PYTHON_BIN" -V 2>&1)"
  else
    printf '  [MISS] %-12s %s is outside 3.10-3.13\n' "python3" "$("$PYTHON_BIN" -V 2>&1)"
    MISSING=1; MISSING_LIST+=("python3.12")
  fi
fi

if [[ $MISSING -eq 1 ]]; then
  echo
  warn "missing system prerequisites"
  echo "  install them first:"
  echo "    $(pkg_hint "${MISSING_LIST[@]}")"
  echo "  then re-run: bash scripts/install.sh"
  echo
  echo "  (On a machine with no audio hardware, e.g. CI, pass --simulate to"
  echo "   install anyway and use \`aivoice setup --simulate\`.)"
  if [[ $SIMULATE -eq 0 ]]; then
    if [[ $CHECK_ONLY -eq 1 ]]; then exit 2; fi
    if [[ $SKIP_SYSTEM -eq 0 ]]; then
      # Documented contract: an incomplete environment is exit 2 (same as
      # --check), so callers can tell it apart from a failed install.
      printf '\033[31merror:\033[0m %s\n' \
        "stopping before changing anything (use --skip-system-deps to override)" >&2
      exit 2
    fi
    warn "continuing because --skip-system-deps was passed"
  fi
fi

if [[ $CHECK_ONLY -eq 1 ]]; then
  info "prerequisites satisfied"
  exit 0
fi

if [[ $DRY_RUN -eq 1 ]]; then
  info "would create a virtualenv at $VENV"
  if [[ $SKIP_DEPS -eq 1 ]]; then
    info "would skip the dependency install (--skip-deps)"
  elif [[ $WITH_PIPER -eq 0 ]]; then
    info "would pip install -r $ROOT/requirements-core.lock (MIT-only: no Piper engine)"
  else
    info "would pip install -r $ROOT/requirements.lock (includes the pinned Piper engine)"
  fi
  info "would pip install --no-deps $ROOT"
  info "would write the launcher $PREFIX/bin/aivoice"
  exit 0
fi

info "creating the virtualenv at $VENV"
if [[ ! -x "$VENV/bin/python" ]]; then
  mkdir -p "$(dirname "$VENV")"
  "$PYTHON_BIN" -m venv "$VENV"
else
  info "reusing the existing virtualenv"
fi

"$VENV/bin/python" -m pip install --upgrade pip --quiet

if [[ $SKIP_DEPS -eq 0 ]]; then
  info "installing the pinned runtime (requirements.lock)"
  LOCK="$ROOT/requirements.lock"
  if [[ $WITH_PIPER -eq 0 ]]; then
    if [[ -f "$ROOT/requirements-core.lock" ]]; then
      LOCK="$ROOT/requirements-core.lock"
    else
      LOCK="$VENV/requirements-core.lock"
      grep -vi '^piper-tts==' "$ROOT/requirements.lock" > "$LOCK"
    fi
    warn "installing without the GPL Piper engine (--license-mode mit)"
  fi
  # The lock already pins the TTS engine (and everything else). Installing the
  # range file afterwards would silently upgrade past the pin, so it is not
  # installed here; requirements-piper.txt is for manual/dev installs.
  "$VENV/bin/pip" install --quiet -r "$LOCK"
else
  warn "skipping dependency install (--skip-deps); the launcher may not work yet"
fi

info "installing AIVoice itself"
"$VENV/bin/pip" install --quiet --no-deps "$ROOT"

BIN="$PREFIX/bin"
mkdir -p "$BIN"
cat > "$BIN/aivoice" <<LAUNCHER
#!/bin/sh
# AIVoice launcher generated by scripts/install.sh
exec "$VENV/bin/aivoice" "\$@"
LAUNCHER
chmod +x "$BIN/aivoice"

mkdir -p "$PREFIX/share/aivoice"
cat > "$PREFIX/share/aivoice/install.json" <<MANIFEST
{
  "version": "$("$VENV/bin/aivoice" --version 2>/dev/null || echo unknown)",
  "venv": "$VENV",
  "launcher": "$BIN/aivoice",
  "source": "$ROOT",
  "piper": $([[ $WITH_PIPER -eq 1 ]] && echo true || echo false),
  "license_mode": "$LICENSE_MODE",
  "simulated_prereqs": $([[ $SIMULATE -eq 1 ]] && echo true || echo false)
}
MANIFEST

info "verifying the installation"
"$VENV/bin/aivoice" --version || die "installed CLI does not run"

if [[ $WITH_PIPER -eq 1 ]]; then
  warn "licensing: this install links piper-tts (GPL-3.0-or-later), so the combined"
  warn "           work is GPL: you may distribute it only with corresponding source."
  warn "           MIT-only install: bash scripts/install.sh --license-mode mit"
else
  info "licensing: MIT-only dependency set (no GPL engine); model terms still apply"
fi

cat <<EOF

$(info "installed")

  next:    aivoice setup        # pick devices, test TTS/LLM, write the config
  then:    aivoice run --profile fast_call

EOF

case ":$PATH:" in
  *":$BIN:"*) ;;
  *) warn "$BIN is not on PATH; add it with:
    export PATH=\"$BIN:\$PATH\"   # put this in ~/.bashrc" ;;
esac
