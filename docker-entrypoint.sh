#!/bin/sh
# AIVoice container entrypoint: preflight models + health, then hand off.
set -eu

if [ $# -eq 0 ]; then
  set -- run
fi

# Images built with WITH_MODELS=1 carry verified weights in /opt/models (image
# layer). Move them into the data root once so a fresh volume starts fast.
if [ ! -d /data/models ] && [ -d /opt/models ]; then
  echo "aivoice: first start - installing baked-in models into /data ..."
  if ! cp -a /opt/models /data/models 2>/dev/null; then
    echo "aivoice: could not write /data/models (check volume ownership);" \
         "falling back to downloading models" >&2
    rm -rf /data/models 2>/dev/null || true
  fi
fi

# Always run the models through a checksummed, resumable downloader; it is
# idempotent (skips verified files) and doubles as a health check. Disable with
# PREFLIGHT=0 for air-gapped or fully offline deployments.
if [ "$1" != "doctor" ] && [ "${PREFLIGHT:-1}" = "1" ]; then
  echo "aivoice: verifying required models (optional Kokoro is not downloaded) ..."
  aivoice download || echo "aivoice: model check incomplete (continuing)"
  aivoice doctor || echo "aivoice: doctor reported issues, continuing anyway"
fi

exec aivoice "$@"
