#!/usr/bin/env bash
# Everything the Colab notebook runs, unattended: setup -> data -> checks -> training
# (retried with a smaller context budget if the GPU runs out of memory) -> plots and
# case studies -> results zip, also copied to RESULTS_DIR (e.g. Google Drive) if set.
# Env: MODEL_PATH, BUDGETS ("24576 16384 12288"); optional PYTHON, RESULTS_DIR,
# RESULTS_ZIP_DIR, JOB_LOG, SKIP_SETUP.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TRAINING_DIR="$(dirname "$HERE")"  # RLM-training (shared rlm_training package)
PROJECT_DIR="$(dirname "$TRAINING_DIR")"
cd "$PROJECT_DIR"
: "${MODEL_PATH:?}" "${BUDGETS:?}"
PY="${PYTHON:-python3}"
TRAIN_LOG="$PROJECT_DIR/outputs/train.log"  # written by scripts/train_remote.sh
stage() { printf '\n=== [%s] %s\n' "$(date +%H:%M)" "$*"; }

keep_logs_on_failure() {
  local rc=$?
  if [[ $rc -ne 0 && -n "${RESULTS_DIR:-}" ]]; then
    mkdir -p "$RESULTS_DIR"
    if [[ -n "${JOB_LOG:-}" ]]; then cp "$JOB_LOG" "$RESULTS_DIR/rlm-FAILED-job.log" || true; fi
    cp "$TRAIN_LOG" "$RESULTS_DIR/rlm-FAILED-train.log" 2>/dev/null || true
    stage "Failed (exit $rc); logs copied to $RESULTS_DIR"
  fi
}
trap keep_logs_on_failure EXIT

if [[ -z "${SKIP_SETUP:-}" ]]; then
  stage "Setup: uv, Python 3.12, pinned SkyRL, Qwen3.5-0.8B"
  "$PY" -m pip install -q uv
  bash scripts/setup_dev.sh
  bash scripts/setup_skyrl.sh
  apt-get update -qq
  apt-get install -y -qq build-essential libnuma-dev
  uvx --from huggingface-hub hf download Qwen/Qwen3.5-0.8B --max-workers 2 \
    --local-dir "$MODEL_PATH"
fi

RUN_NAME=""
for BUDGET in $BUDGETS; do
  RUN="pilot-windowed-$((BUDGET / 1024))k"
  stage "Data and checks, context budget $BUDGET tokens"
  bash RLM-training/pilot/scripts/prepare_data.sh --budget "$BUDGET"
  bash RLM-training/pilot/scripts/train_pilot.sh --preflight --tokenizer "$MODEL_PATH"
  bash RLM-training/pilot/scripts/train_pilot.sh --backend-preflight --tokenizer "$MODEL_PATH"
  stage "Training $RUN"
  if RUN_NAME="$RUN" bash RLM-training/pilot/scripts/train_pilot.sh; then
    RUN_NAME="$RUN"
    break
  fi
  if ! grep -qiE "out of memory|OutOfMemoryError" "$TRAIN_LOG"; then
    stage "Training failed for a reason other than GPU memory; see the log above"
    exit 1
  fi
  stage "Out of memory at $BUDGET tokens"
  if command -v nvidia-smi >/dev/null; then  # free GPU memory held by leftover workers
    pkill -f "ray::|raylet|gcs_server|vllm" || true
    sleep 20
  fi
done
if [[ -z "$RUN_NAME" ]]; then
  stage "Out of GPU memory at every budget ($BUDGETS)"
  exit 1
fi

stage "Plots and case studies for $RUN_NAME"
RUN_NAME="$RUN_NAME" bash RLM-training/pilot/scripts/make_results.sh
BUNDLE="$PROJECT_DIR/outputs/rlm-$RUN_NAME-results"
OUT="RLM-training/pilot/outputs/$RUN_NAME"
rm -rf "$BUNDLE"
mkdir -p "$BUNDLE" "${RESULTS_ZIP_DIR:=$PROJECT_DIR/outputs}"
cp -r "RLM-training/pilot/results/$RUN_NAME" "$BUNDLE/results"
cp -r "$OUT/tensorboard" "$BUNDLE/tensorboard"
cp -r "$OUT/export/dumped_evals" "$BUNDLE/dumped_evals"
cp "$TRAIN_LOG" "$BUNDLE/train.log"
ZIP="$RESULTS_ZIP_DIR/rlm-$RUN_NAME-results.zip"
rm -f "$ZIP"
(cd "$BUNDLE" && "$PY" -m zipfile -c "$ZIP" results tensorboard dumped_evals train.log)
if [[ -n "${RESULTS_DIR:-}" ]]; then
  mkdir -p "$RESULTS_DIR"
  cp "$ZIP" "$RESULTS_DIR/"
  stage "Saved $RESULTS_DIR/$(basename "$ZIP")"
fi
stage "Done: $ZIP"
