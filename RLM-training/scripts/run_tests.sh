#!/usr/bin/env bash
# CPU tests for RLM-training, using the same pinned packages as Zian's preflight.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROJECT_DIR="$(dirname "$HERE")"
cd "$PROJECT_DIR"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$PROJECT_DIR/.uv-cache}"
export UV_PYTHON_INSTALL_DIR="$PROJECT_DIR/.python"
export HF_DATASETS_CACHE="$PROJECT_DIR/.cache/datasets"
export PYTHONPATH="$PROJECT_DIR/src:$PROJECT_DIR/SkyRL:$HERE:$HERE/tests"
uv run --isolated --no-project --python 3.12 \
  --with "$PROJECT_DIR/SkyRL/skyrl-gym" \
  --with 'datasets==5.0.1' --with 'transformers==5.16.1' \
  --with 'loguru==0.7.3' --with 'omegaconf==2.3.1' --with 'jinja2==3.1.6' \
  --with 'matplotlib==3.11.2' --with 'tensorboard==2.21.0' \
  python -m unittest discover -s "$HERE/tests" "$@"
