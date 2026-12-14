#!/usr/bin/env bash
# Usage: bash RLM-training/final/scripts/train_final.sh [--eval-only NAME] [key=value ...]
# SkyRL GRPO with LoRA on Zian's 1k set, resumable from RUN_DIR/checkpoints.
# Env: MODEL_PATH (local dir; the warm-start merged model), DATA (staged dir with
#   train/val30/val100.jsonl), RUN_DIR; optional LORA_RANK (32), LORA_ALPHA (32),
#   LR (1e-5), EPOCHS (1), MICRO_BATCH (1; sequences per GPU pass), MAX_STEPS,
#   CKPT_INTERVAL (25), EVAL_INTERVAL (25), EVAL_BEFORE_TRAIN (true), RUN_NAME (final).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TRAINING_DIR="$(dirname "$HERE")"  # RLM-training (shared rlm_training package)
PROJECT_DIR="$(dirname "$TRAINING_DIR")"
: "${MODEL_PATH:?}" "${DATA:?}" "${RUN_DIR:?}"
BUDGET=16384  # the data was prepared at this budget; no fallback (it would change the data)
LORA_RANK="${LORA_RANK:-32}"
case "$LORA_RANK" in 8|16|32|64|128|256|320|512) ;;
  *) echo "LORA_RANK must be one vLLM accepts: 8 16 32 64 128 256 320 512" >&2; exit 1 ;; esac
VAL="$DATA/val30.jsonl"
MODE=()
if [[ "${1:-}" == --eval-only ]]; then
  # Plain weights, no LoRA: SkyRL only serves its LoRA after a training weight sync.
  # No colocation: colocated SkyRL sleeps vLLM at level 2, which discards the weights,
  # and only a training weight sync restores them (eval-only would serve zeros: "!!!!").
  MODE=("$1" "$2"); shift 2
  VAL="$DATA/val100.jsonl"
  set -- "$@" trainer.policy.model.lora.rank=0 trainer.placement.colocate_all=false
fi
STEPS=()
if [[ -n "${MAX_STEPS:-}" ]]; then STEPS=("trainer.max_training_steps=$MAX_STEPS"); fi
export MODEL_PATH TRAIN_DATA="$DATA/train.jsonl" VAL_DATA="$VAL"
export TRAIN_MODULE=rlm_training.train EXTRA_EDITABLE="$TRAINING_DIR"
export TENSORBOARD_DIR="$RUN_DIR/tensorboard"
mkdir -p "$RUN_DIR"
exec bash "$PROJECT_DIR/scripts/train_remote.sh" \
  ${MODE[@]+"${MODE[@]}"} --run-dir "$RUN_DIR" --full-val "$DATA/val100.jsonl" \
  generator.step_wise_trajectories=true \
  generator.merge_stepwise_output=false \
  generator.max_input_length="$BUDGET" \
  "generator.inference_engine.engine_init_kwargs={\"max_model_len\":$((BUDGET + 512))}" \
  generator.inference_engine.max_num_seqs=16 \
  generator.inference_engine.max_num_batched_tokens=8192 \
  generator.n_samples_per_prompt=4 \
  trainer.policy.model.lora.rank="$LORA_RANK" \
  trainer.policy.model.lora.alpha="${LORA_ALPHA:-32}" \
  trainer.policy.optimizer_config.lr="${LR:-1e-5}" \
  trainer.seed=42 \
  trainer.train_batch_size=4 \
  trainer.policy_mini_batch_size=4 \
  trainer.micro_train_batch_size_per_gpu="${MICRO_BATCH:-1}" \
  trainer.micro_forward_batch_size_per_gpu="${MICRO_BATCH:-1}" \
  trainer.epochs="${EPOCHS:-1}" \
  trainer.eval_before_train="${EVAL_BEFORE_TRAIN:-true}" \
  trainer.eval_interval="${EVAL_INTERVAL:-25}" \
  trainer.eval_batch_size=100 \
  trainer.dump_eval_results=false \
  trainer.logger=tensorboard \
  trainer.resume_mode=latest \
  trainer.ckpt_interval="${CKPT_INTERVAL:-25}" \
  trainer.max_ckpts_to_keep=2 \
  trainer.hf_save_interval=-1 \
  trainer.export_path="$RUN_DIR/export" \
  trainer.ckpt_path="$RUN_DIR/checkpoints" \
  trainer.run_name="${RUN_NAME:-final}" \
  ${STEPS[@]+"${STEPS[@]}"} \
  "$@"
