#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$PROJECT_DIR/.uv-cache}"
export UV_PYTHON_INSTALL_DIR="$PROJECT_DIR/.python"
uv python install 3.12
uv sync --python 3.12
printf 'Development environment ready. Run: bash scripts/dev.sh -m rlm_monitor smoke\n'
