#!/usr/bin/env bash
# Usage: MODEL_PATH=models/Qwen3.5-0.8B bash RLM-training/pilot/scripts/prepare_data.sh [--budget N]
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TRAINING_DIR="$(dirname "$HERE")"  # RLM-training (shared rlm_training package)
PROJECT_DIR="$(dirname "$TRAINING_DIR")"
: "${MODEL_PATH:?Set MODEL_PATH to a local model or tokenizer directory}"
cd "$PROJECT_DIR"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$PROJECT_DIR/.uv-cache}"
export UV_PYTHON_INSTALL_DIR="$PROJECT_DIR/.python"
export PYTHONPATH="$PROJECT_DIR/src:$TRAINING_DIR"
uv run --isolated --no-project --python 3.12 \
  --with 'transformers==5.16.1' --with 'jinja2==3.1.6' \
  python -m rlm_training.pilot.prepare --tokenizer "$MODEL_PATH" "$@"
