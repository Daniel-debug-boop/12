#!/usr/bin/env bash
# Convenience launcher: ./scripts/run.sh [--mode translate] [--set ...]
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
exec "$ROOT/.venv/bin/python" -m aivoice run "$@"
