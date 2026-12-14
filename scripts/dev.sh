#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ ! -x "$PROJECT_DIR/.venv/bin/python" ]]; then
  printf 'Run bash scripts/setup_dev.sh first.\n' >&2
  exit 1
fi
# Run directly from this checkout during development.
export PYTHONPATH="$PROJECT_DIR/src${PYTHONPATH:+:$PYTHONPATH}"
cd "$PROJECT_DIR"
exec "$PROJECT_DIR/.venv/bin/python" "$@"
