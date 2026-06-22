#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-$ROOT/build}"
DIST_DIR="${DIST_DIR:-$ROOT/dist}"
EXE="$BUILD_DIR/QtYoloSystem"

if [[ ! -x "$EXE" ]]; then
  echo "未找到可执行文件：$EXE" >&2
  echo "请先运行：./scripts/build.sh" >&2
  exit 1
fi

rm -rf "$DIST_DIR"
mkdir -p "$DIST_DIR/resources"
cp "$EXE" "$DIST_DIR/"
cp -r "$ROOT/python" "$DIST_DIR/resources/"
cp "$ROOT/pyproject.toml" "$ROOT/uv.lock" "$DIST_DIR/resources/"
if [[ -d "$ROOT/.tools/uv" ]]; then
  mkdir -p "$DIST_DIR/resources/.tools"
  cp -r "$ROOT/.tools/uv" "$DIST_DIR/resources/.tools/"
fi

cat > "$DIST_DIR/run.sh" <<'RUNEOF'
#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export UV_CACHE_DIR="$HERE/.uv-cache"
export UV_PROJECT_ENVIRONMENT="$HERE/resources/.venv"
export QTYOLO_PROJECT_ROOT="$HERE/resources"
cd "$HERE"
exec "$HERE/QtYoloSystem" "$@"
RUNEOF
chmod +x "$DIST_DIR/run.sh"

echo "Deployment created at $DIST_DIR"
