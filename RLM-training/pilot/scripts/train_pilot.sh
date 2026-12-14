#!/usr/bin/env bash
# Usage: bash RLM-training/pilot/scripts/train_pilot.sh [--preflight|--backend-preflight] [key=value ...]
# Zian's launcher (scripts/train_remote.sh) + pilot data, guarded env and pilot settings.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TRAINING_DIR="$(dirname "$HERE")"  # RLM-training (shared rlm_training package)
PROJECT_DIR="$(dirname "$TRAINING_DIR")"
DATA="${PILOT_DATA:-$HERE/data/skyrl}"
RUN_NAME="${RUN_NAME:-pilot}"
OUT="$HERE/outputs/$RUN_NAME"
MODE=()
case "${1:-}" in --preflight|--backend-preflight) MODE=("$1"); shift ;; esac
BUDGET="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["context_budget_tokens"])' \
  "$DATA/manifest.json")"
export TRAIN_DATA="$DATA/train.jsonl" VAL_DATA="$DATA/test.jsonl"
export TRAIN_MODULE=rlm_training.train EXTRA_EDITABLE="$TRAINING_DIR"
export TENSORBOARD_DIR="$OUT/tensorboard"
mkdir -p "$OUT"
cp "$DATA/manifest.json" "$OUT/data_manifest.json"
exec bash "$PROJECT_DIR/scripts/train_remote.sh" ${MODE[@]+"${MODE[@]}"} \
  generator.step_wise_trajectories=true \
  generator.merge_stepwise_output=false \
  generator.max_input_length="$BUDGET" \
  "generator.inference_engine.engine_init_kwargs={\"max_model_len\":$((BUDGET + 512))}" \
  generator.inference_engine.max_num_seqs=16 \
  generator.inference_engine.max_num_batched_tokens=8192 \
  generator.n_samples_per_prompt=4 \
  trainer.train_batch_size=4 \
  trainer.policy_mini_batch_size=4 \
  trainer.epochs="${EPOCHS:-5}" \
  trainer.eval_before_train=true \
  trainer.eval_interval=3 \
  trainer.eval_batch_size=8 \
  trainer.logger=tensorboard \
  trainer.ckpt_interval=-1 \
  trainer.export_path="$OUT/export" \
  trainer.ckpt_path="$OUT/checkpoints" \
  trainer.run_name="$RUN_NAME" \
  "$@"
