#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-$ROOT/build}"
EXE="$BUILD_DIR/QtYoloSystem"

if [[ ! -x "$EXE" ]]; then
  echo "未找到可执行文件：$EXE" >&2
  echo "请先运行：./scripts/build.sh" >&2
  exit 1
fi

export QTYOLO_PROJECT_ROOT="$ROOT"
export UV_CACHE_DIR="$ROOT/.uv-cache"
export UV_PROJECT_ENVIRONMENT="$ROOT/.venv"
cd "$ROOT"
exec "$EXE" "$@"
