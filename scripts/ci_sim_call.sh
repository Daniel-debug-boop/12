#!/usr/bin/env bash
# Simulated live call, sized for CI: no models, no audio device, ~20 s.
#
# The simulated microphone drives the real pipeline threads (VAD, denoise,
# queues, metrics) with a paced synthetic signal, so a regression in the live
# path fails here instead of in someone's headphones. `--mode vad` needs no
# weights, which is what makes it usable on every push; the real-model path is
# covered by the nightly E2E workflow.
#
#   ./scripts/ci_sim_call.sh            # 20 s of synthetic audio at 4x
#   ./scripts/ci_sim_call.sh --duration 60 --speed 2
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

DURATION=20
SPEED=4
PYTHON="${PYTHON:-$ROOT/.venv/bin/python}"
[[ -x "$PYTHON" ]] || PYTHON="$(command -v python3)"

REPORT="${AIVOICE_SIM_REPORT:-$ROOT/logs/ci-sim-call.json}"
mkdir -p "$(dirname "$REPORT")"
LOG="$REPORT.log"

echo "==> simulated live call (mode=vad, ${DURATION}s at ${SPEED}x)"
# `if !` rather than `cmd; status=$?`: under `set -e` the shell exits before the
# status is ever read, so the log that explains the failure was never printed.
if ! "$PYTHON" scripts/stress_simulated_mic.py \
  --mode vad \
  --source synth \
  --duration "$DURATION" \
  --speed "$SPEED" \
  --ram-mb 2048 \
  --json "$REPORT" \
  > "$LOG" 2>&1; then
  tail -n 30 "$LOG"
  echo "error: simulated call failed (full log: $LOG)" >&2
  exit 1
fi
tail -n 10 "$LOG"

# The run must have produced a report that shows audio actually flowed through
# the pipeline; a zero-frame run would otherwise pass silently.
"$PYTHON" - "$REPORT" <<'PY'
import json
import pathlib
import sys

path = pathlib.Path(sys.argv[1])
if not path.exists():
    raise SystemExit(f"error: no report at {path}")
report = json.loads(path.read_text())
streams = report.get("streams") or []
frames = sum(int((s.get("mic") or {}).get("frames", 0)) for s in streams)
peak = float((report.get("guard") or {}).get("peak_rss_mb") or 0.0)
print(f"streams={len(streams)} frames={frames} peak_rss={peak:.0f} MB")
if frames <= 0:
    raise SystemExit("error: the simulated call processed no frames")
if peak > 2400:
    raise SystemExit(f"error: peak RSS {peak:.0f} MB exceeds the 2400 MB CI budget")
PY

echo "==> simulated live call OK"
