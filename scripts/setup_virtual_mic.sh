#!/usr/bin/env bash
# Create a PulseAudio/PipeWire null sink named "AI_Clean_Microphone" so
# Discord, Zoom, Upwork, Steam etc. can select it as their microphone.
# Run:  bash scripts/setup_virtual_mic.sh
set -euo pipefail

SINK="AI_Clean_Microphone"

if command -v pactl >/dev/null 2>&1; then
    if pactl list sinks short | grep -q "$SINK"; then
        echo "sink '$SINK' already exists"
    else
        pactl load-module module-null-sink sink_name="$SINK" sink_properties="device.description=$SINK"
        echo "created sink '$SINK'"
    fi
    # Expose as a source (monitor) that apps see as a mic
    if ! pactl list sources short | grep -q "${SINK}.monitor"; then
        pactl load-module module-remap-source source_name="${SINK}_mic" master="${SINK}.monitor" source_properties="device.description=${SINK}_Microphone"
        echo "created source '${SINK}_mic'"
    fi
    echo "Select '${SINK}' / '${SINK}_mic' in your app's audio settings."
elif command -v pw-cli >/dev/null 2>&1; then
    echo "PipeWire detected: create the null sink via 'pw-cli create-node adapter' or use the PipeWire GUI (qpwgraph)."
    echo "Recommended: install 'pipewire-pulse' and re-run this script."
else
    echo "No PulseAudio/PipeWire found. On Windows use VB-CABLE; on macOS use BlackHole."
    exit 1
fi