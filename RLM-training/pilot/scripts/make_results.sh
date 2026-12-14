#!/usr/bin/env bash
# Usage: RUN_NAME=pilot bash RLM-training/pilot/scripts/make_results.sh
# Plots (results/<run>/plots) and case-study files (results/<run>/cases) from a finished run.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TRAINING_DIR="$(dirname "$HERE")"  # RLM-training (shared rlm_training package)
PROJECT_DIR="$(dirname "$TRAINING_DIR")"
RUN_NAME="${RUN_NAME:-pilot}"
cd "$PROJECT_DIR"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$PROJECT_DIR/.uv-cache}"
export UV_PYTHON_INSTALL_DIR="$PROJECT_DIR/.python"
export PYTHONPATH="$PROJECT_DIR/src:$TRAINING_DIR"
uv run --isolated --no-project --python 3.12 \
  --with 'matplotlib==3.11.2' --with 'tensorboard==2.21.0' \
  python -m rlm_training.pilot.plots --run "$RUN_NAME"
uv run --isolated --no-project --python 3.12 python -m rlm_training.pilot.cases --run "$RUN_NAME"
cp "$HERE/outputs/$RUN_NAME/data_manifest.json" "$HERE/results/$RUN_NAME/"
