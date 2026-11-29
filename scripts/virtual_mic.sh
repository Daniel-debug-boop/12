#!/usr/bin/env bash
# Virtual microphone management for PulseAudio and PipeWire (pipewire-pulse).
#
#   ./scripts/virtual_mic.sh on|off|status|default-on|default-off
#   ./scripts/virtual_mic.sh service-install|service-uninstall
#
# The sink is where AIVoice plays; the remapped source is what Zoom, Discord,
# Chrome/Meet, Waydroid and emulators select as a microphone.
set -euo pipefail

SINK="AI_Virtual_Mic"
SOURCE="AI_Clean_Mic"
SINK_DESC="AI_Voice_Output"
SOURCE_DESC="AI_Clean_Microphone"
STATE_DIR="${XDG_RUNTIME_DIR:-/tmp}/aivoice"
DEFAULT_STATE="$STATE_DIR/previous-default-source"

if [[ -t 1 ]]; then
  G=$'\033[32m'; Y=$'\033[33m'; R=$'\033[31m'; B=$'\033[1m'; N=$'\033[0m'
else
  G=""; Y=""; R=""; B=""; N=""
fi

die() { echo "${R}error:${N} $*" >&2; exit 1; }
info() { echo "${G}*${N} $*"; }
warn() { echo "${Y}!${N} $*"; }

need_pactl() {
  command -v pactl >/dev/null 2>&1 || die "pactl not found. Install pulseaudio-utils (or pipewire-pulse)."
  pactl info >/dev/null 2>&1 || die "cannot reach PulseAudio/PipeWire. Is the audio server running?"
}

sink_exists()   { pactl list short sinks   | awk '{print $2}' | grep -qx "$SINK"; }
source_exists() { pactl list short sources | awk '{print $2}' | grep -qx "$SOURCE"; }

module_for_sink() {
  pactl list short modules | awk -v s="sink_name=$SINK" 'index($0,s){print $1; exit}'
}
module_for_source() {
  pactl list short modules | awk -v s="source_name=$SOURCE" 'index($0,s){print $1; exit}'
}

create() {
  need_pactl
  mkdir -p "$STATE_DIR"

  if sink_exists; then
    info "sink ${B}$SINK${N} already exists"
  else
    local idx
    idx=$(pactl load-module module-null-sink \
      sink_name="$SINK" \
      sink_properties="device.description=$SINK_DESC" \
      rate=48000)
    info "created sink ${B}$SINK${N} (module $idx) -> ${SINK_DESC}"
  fi

  if source_exists; then
    info "source ${B}$SOURCE${N} already exists"
  else
    local idx
    idx=$(pactl load-module module-remap-source \
      master="${SINK}.monitor" \
      source_name="$SOURCE" \
      source_properties="device.description=$SOURCE_DESC")
    info "created source ${B}$SOURCE${N} (module $idx) -> ${SOURCE_DESC}"
  fi

  echo
  echo "  Apps: choose ${B}${SOURCE_DESC}${N} (${SOURCE}) as the microphone."
  echo "  AIVoice: plays into ${B}${SINK}${N} (${SINK_DESC})."
  echo "  Persist across reboots: ${B}$0 service-install${N}"
}

destroy() {
  need_pactl
  local idx
  idx=$(module_for_source)
  if [[ -n "${idx:-}" ]]; then
    pactl unload-module "$idx" && info "removed source $SOURCE"
  fi
  idx=$(module_for_sink)
  if [[ -n "${idx:-}" ]]; then
    pactl unload-module "$idx" && info "removed sink $SINK"
  fi
  if ! sink_exists && ! source_exists; then
    info "virtual microphone is off"
  else
    warn "some modules are still loaded; check: pactl list short modules | grep -E 'null-sink|remap'"
  fi
}

status() {
  need_pactl
  echo "${B}virtual microphone status${N}"
  if sink_exists; then
    echo "  ${G}on${N}  sink:   $SINK ($(pactl list short sinks | awk -v s="$SINK" '$2==s{print $4}'))"
  else
    echo "  ${R}off${N} sink:   $SINK"
  fi
  if source_exists; then
    echo "  ${G}on${N}  source: $SOURCE"
  else
    echo "  ${R}off${N} source: $SOURCE"
  fi
  local defsrc defsink
  defsrc=$(pactl get-default-source 2>/dev/null || pactl info | awk -F': ' '/Default Source/{print $2}')
  defsink=$(pactl get-default-sink 2>/dev/null || pactl info | awk -F': ' '/Default Sink/{print $2}')
  echo "  default source: ${defsrc:-?}"
  echo "  default sink:   ${defsink:-?}"
  echo "  server:         $(pactl info | awk -F': ' '/Server Name/{print $2}')"
}

default_on() {
  need_pactl
  source_exists || die "source $SOURCE does not exist; run '$0 on' first"
  mkdir -p "$STATE_DIR"
  if [[ ! -f "$DEFAULT_STATE" ]]; then
    pactl get-default-source 2>/dev/null > "$DEFAULT_STATE" || true
  fi
  pactl set-default-source "$SOURCE"
  info "default source -> $SOURCE (previous saved)"
}

default_off() {
  need_pactl
  if [[ -s "$DEFAULT_STATE" ]]; then
    local prev
    prev=$(cat "$DEFAULT_STATE")
    pactl set-default-source "$prev" && info "default source restored -> $prev"
    rm -f "$DEFAULT_STATE"
  else
    warn "no saved default source; leaving it unchanged"
  fi
}

service_install() {
  local script unit
  script=$(readlink -f "$0")
  unit="$HOME/.config/systemd/user/aivoice-virtualmic.service"
  mkdir -p "$(dirname "$unit")"
  cat > "$unit" <<EOF
[Unit]
Description=AIVoice virtual microphone (null sink + remap source)
After=pipewire-pulse.service pulseaudio.service
PartOf=graphical-session.target

[Service]
Type=oneshot
RemainAfterExit=yes
ExecStart=/usr/bin/env bash $script on
ExecStop=/usr/bin/env bash $script off
TimeoutStartSec=15

[Install]
WantedBy=default.target
EOF
  systemctl --user daemon-reload
  systemctl --user enable --now aivoice-virtualmic.service
  info "installed and started $unit"
  warn "for it to run before login: sudo loginctl enable-linger $USER"
}

service_uninstall() {
  local unit="$HOME/.config/systemd/user/aivoice-virtualmic.service"
  systemctl --user disable --now aivoice-virtualmic.service 2>/dev/null || true
  rm -f "$unit"
  systemctl --user daemon-reload || true
  info "service removed (modules left as-is; run '$0 off' to unload)"
}

case "${1:-}" in
  on)                create ;;
  off)               destroy ;;
  status)            status ;;
  default-on)        default_on ;;
  default-off)       default_off ;;
  service-install)   service_install ;;
  service-uninstall) service_uninstall ;;
  *)
    cat <<EOF
usage: $0 <command>

  on                 create the null sink + remapped source
  off                unload them
  status             show sink/source/defaults
  default-on         make AI_Clean_Mic the system default microphone
  default-off        restore the previous default microphone
  service-install    install a systemd --user unit (survives reboot)
  service-uninstall  remove that unit
EOF
    exit 2
    ;;
esac
