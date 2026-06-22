#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-$ROOT/build}"
BUILD_TYPE="${BUILD_TYPE:-Release}"
GENERATOR="${GENERATOR:-Unix Makefiles}"
JOBS="${JOBS:-$(nproc 2>/dev/null || echo 4)}"

# GCC's C++ wrapper uses #include_next for C headers. Explicitly injecting
# /usr/include through these variables can hide stdlib.h on GCC 16.
unset CPATH CPLUS_INCLUDE_PATH C_INCLUDE_PATH

cmake -S "$ROOT" -B "$BUILD_DIR" -G "$GENERATOR" \
  -DCMAKE_BUILD_TYPE="$BUILD_TYPE" \
  -DBUILD_TESTING=ON \
  "$@"

cmake --build "$BUILD_DIR" --parallel "$JOBS"
