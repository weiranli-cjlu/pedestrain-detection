#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-$ROOT/build}"

export QTYOLO_PROJECT_ROOT="$ROOT"
export UV_CACHE_DIR="$ROOT/.uv-cache"
export UV_PROJECT_ENVIRONMENT="$ROOT/.venv"

ctest --test-dir "$BUILD_DIR" --output-on-failure
uv run --frozen pytest
