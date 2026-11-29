#!/usr/bin/env bash
# Build distributable artifacts into dist/:
#   aivoice-<ver>.tar.gz        source distribution (for users to install)
#   aivoice-<ver>-py3-none-any.whl  wheel (pip install <file>)
#   SHA256SUMS                  checksums for verification
#
#   ./scripts/release.sh               # clean build
#   ./scripts/release.sh --keep        # keep previous dist/ contents
#
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
dist="$ROOT/dist"

PY=""
for cand in .venv/bin/python python3.12 python3.11 python3.10 python3; do
  if command -v "$cand" >/dev/null 2>&1; then PY="$cand"; break; fi
done
[[ -n "$PY" ]] || { echo "error: no python3 found" >&2; exit 1; }

if ! "$PY" -c "import build" >/dev/null 2>&1; then
  echo "==> installing python-build"
  "$PY" -m pip install -q build
fi

[[ "${1:-}" == "--keep" ]] || rm -rf "$dist"

echo "==> building sdist + wheel"
"$PY" -m build --sdist --wheel -o "$dist"

echo "==> checksums"
(cd "$dist" && sha256sum aivoice-*.tar.gz aivoice-*.whl > SHA256SUMS)

echo
ls -la "$dist"
echo
cat "$dist/SHA256SUMS"