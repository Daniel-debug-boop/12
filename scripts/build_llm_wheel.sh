#!/usr/bin/env bash
# Build the llama-cpp-python wheel the installer looks for, without installing it.
#
#   ./scripts/build_llm_wheel.sh                 # CPU wheel into bundle/cpu
#   ./scripts/build_llm_wheel.sh --cuda          # CUDA wheel into bundle/cuda
#   ./scripts/build_llm_wheel.sh --publish llm-wheel-v1   # build + gh release upload
#
# CI runs the CPU build (ubuntu-22.04). A CUDA wheel needs the CUDA toolkit at
# build time, which hosted runners lack, so it is built on a GPU machine like
# this and uploaded to the same release; the installer then downloads it and the
# target box only needs a driver.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

VERSION="0.3.38"
VARIANT="cpu"
OUT=""
PUBLISH=""
PYTHON="${PYTHON:-python3}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --version) VERSION="$2"; shift ;;
    --cuda)    VARIANT="cuda" ;;
    --out)     OUT="$2"; shift ;;
    --publish) PUBLISH="$2"; shift ;;
    -h|--help) sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
  shift
done

OUT="${OUT:-$ROOT/bundle/$VARIANT}"
mkdir -p "$OUT"

# GGML_NATIVE=OFF keeps the binary portable; the installer picks this wheel for
# every machine of the same platform, not just the one that built it.
CMAKE_ARGS="-DGGML_NATIVE=OFF -DGGML_OPENMP=ON"
if [[ "$VARIANT" == "cuda" ]]; then
  CMAKE_ARGS="$CMAKE_ARGS -DGGML_CUDA=on"
fi; export CMAKE_ARGS

echo "==> building llama-cpp-python $VERSION ($VARIANT) into $OUT"
JOBS="$(nproc 2>/dev/null || echo 2)"
CMAKE_BUILD_PARALLEL_LEVEL="$JOBS" MAKEFLAGS="-j$JOBS" \
  "$PYTHON" -m pip wheel --no-deps -w "$OUT" "llama-cpp-python==$VERSION"

wheel="$(ls -1t "$OUT"/llama_cpp_python-*.whl | head -1)"
( cd "$OUT" && sha256sum "$(basename "$wheel")" > index.txt )
echo "==> wheel: $wheel"
cat "$OUT/index.txt"

if [[ -n "$PUBLISH" ]]; then
  command -v gh >/dev/null || { echo "error: gh CLI not found for --publish" >&2; exit 1; }
  gh release view "$PUBLISH" >/dev/null 2>&1 || \
    gh release create "$PUBLISH" --title "LLM wheel ${PUBLISH#llm-wheel-}" \
      --notes "Prebuilt llama-cpp-python for scripts/install_system.sh."
  gh release upload "$PUBLISH" "$OUT"/* --clobber
  echo "==> published to $PUBLISH"
fi
