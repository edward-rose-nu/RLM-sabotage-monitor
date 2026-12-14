#!/usr/bin/env bash
# Everything the final-run notebook does, resumable across Colab sessions:
#   lock -> setup -> data -> pull checkpoint -> warm start (once) -> pre-GRPO evals (once)
#   -> GRPO (uploads each checkpoint) -> report.
# Env: HF_REPO, HF_TOKEN; optional RUN_NAME (final), MAX_STEPS, CKPT_INTERVAL,
#   TAKEOVER_STALE_LOCK (0/1), STALE_MINUTES (20), SYNC_INTERVAL (300 s),
#   LORA_RANK (32), LORA_ALPHA (32), LR (1e-5), NEXT_PER_RUN (2), PYTHON, SKIP_SETUP,
#   SKIP_EVALS (comma-separated pre-GRPO evals to defer, e.g. base; run them later with
#   train_final.sh --eval-only NAME), MICRO_BATCH (1), TOOLS (0/1: a prompt saying earlier
#   events leave view; RUN_NAME defaults to tools), ASK (0/1: TOOLS plus ask, one recursive
#   call; RUN_NAME defaults to ask), TOOL_DEMOS (tool-use demonstrations for the warm
#   start, a path in the repo; see rlm_training/final/scripted.py).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TRAINING_DIR="$(dirname "$HERE")"  # RLM-training (shared rlm_training package)
PROJECT_DIR="$(dirname "$TRAINING_DIR")"
cd "$PROJECT_DIR"
: "${HF_REPO:?Set HF_REPO}" "${HF_TOKEN:?Set HF_TOKEN}"
# RLM mode: ASK=1 (tools plus the recursive ask) implies TOOLS=1 (read/search/note).
MODE=""; [[ "${TOOLS:-0}" == 1 ]] && MODE=tools; [[ "${ASK:-0}" == 1 ]] && MODE=ask
DEFAULT_RUN="${MODE:-final}"
export RUN_NAME="${RUN_NAME:-$DEFAULT_RUN}" LORA_RANK="${LORA_RANK:-32}" LORA_ALPHA="${LORA_ALPHA:-32}"
export NEXT_PER_RUN="${NEXT_PER_RUN:-2}"
export LR="${LR:-1e-5}" HF_XET_HIGH_PERFORMANCE=1
PY="${PYTHON:-python3}"
RUN_DIR="$HERE/outputs/$RUN_NAME"
DATA="$PROJECT_DIR/data/processed/mrt-monitor-1000"
BASE="$PROJECT_DIR/models/Qwen3.5-2B"
TAG="qwen3.5-2b-r${LORA_RANK}-a${LORA_ALPHA}-n${NEXT_PER_RUN}"  # new settings -> new warm start
STAGE=(); BUILD=()
if [[ -n "$MODE" ]]; then
  if [[ "$RUN_NAME" == final ]]; then echo "TOOLS/ASK must not resume the final run" >&2; exit 1; fi
  DATA="$DATA-$MODE" STAGE=(--rlm "$MODE") TAG="$TAG-$MODE"
fi
if [[ -n "${TOOL_DEMOS:-}" ]]; then
  [[ -n "$MODE" ]] || { echo "TOOL_DEMOS needs TOOLS=1 or ASK=1" >&2; exit 1; }
  BUILD=(--demos "$PROJECT_DIR/$TOOL_DEMOS")
  TAG="$TAG-d$(sha256sum "$PROJECT_DIR/$TOOL_DEMOS" | cut -c1-8)"  # new demos -> new warm start
fi
WARM="$PROJECT_DIR/models/warm-$TAG"
STOP="$RUN_DIR/.stop-sync"
mkdir -p "$RUN_DIR/logs"
exec > >(tee -a "$RUN_DIR/logs/run_final.log") 2>&1
# ask runs log every answered ask (span, question, answer) to check the helper's answers
[[ "$MODE" == ask ]] && export ASK_LOG="${ASK_LOG:-$RUN_DIR/logs/asks.jsonl}"
stage() { printf '\n=== [%s] %s\n' "$(date +%H:%M)" "$*"; }
hub() {
  PYTHONPATH="$TRAINING_DIR" UV_PYTHON_INSTALL_DIR="$PROJECT_DIR/.python" \
    uv run -q --isolated --no-project --python 3.12 --with 'huggingface_hub==1.32.0' \
    python -m rlm_training.final.hub --repo "$HF_REPO" --run "$RUN_NAME" "$@"
}
skyrl_py() {  # SkyRL's locked GPU environment (torch, peft, skyrl-gym)
  (cd "$PROJECT_DIR/SkyRL" && UV_PYTHON_INSTALL_DIR="$PROJECT_DIR/.python" \
    uv run --isolated --frozen --python 3.12 --extra fsdp --with-editable "$PROJECT_DIR" \
    --with-editable "$TRAINING_DIR" python "$@")
}

if [[ -z "${SKIP_SETUP:-}" ]]; then "$PY" -m pip install -q uv; fi
NAME="$(hub whoami)"
stage "Run $RUN_NAME in $HF_REPO, as $NAME"
hub check-lock --name "$NAME" --stale-minutes "${STALE_MINUTES:-20}"

if [[ -z "${SKIP_SETUP:-}" ]]; then
  stage "Setup: Python 3.12, pinned SkyRL, Qwen3.5-2B"
  bash scripts/setup_dev.sh
  bash scripts/setup_skyrl.sh
  apt-get update -qq && apt-get install -y -qq build-essential libnuma-dev
  uvx --from 'huggingface-hub==1.32.0' hf download Qwen/Qwen3.5-2B --local-dir "$BASE"
  # Data rows name the 0.8B tokenizer; the env loads it from the HF cache.
  uvx --from 'huggingface-hub==1.32.0' hf download Qwen/Qwen3.5-0.8B \
    --include '*.json' --include '*.jinja' --include '*.txt'
fi
"$PY" - "$BASE" <<'EOF'
import hashlib, sys
from pathlib import Path
from huggingface_hub import hf_hub_download
small = Path(hf_hub_download("Qwen/Qwen3.5-0.8B", "tokenizer.json", local_files_only=True))
same = hashlib.sha256(small.read_bytes()).digest() == hashlib.sha256((Path(sys.argv[1]) / "tokenizer.json").read_bytes()).digest()
sys.exit(0 if same else "Qwen3.5-2B and 0.8B tokenizers differ: the 16k data prep no longer holds")
EOF

stage "Data: Zian's 1k set at 16384 tokens (900 train, 100 val, 30-row eval subset)"
PYTHONPATH="$TRAINING_DIR" "$PY" -m rlm_training.final.scripted stage \
  --archive datasets/mrt-monitor-1000.zip --out "$DATA" ${STAGE[@]+"${STAGE[@]}"}

TAKE=(); if [[ "${TAKEOVER_STALE_LOCK:-0}" == 1 ]]; then TAKE=(--takeover-stale); fi
hub acquire --name "$NAME" --stale-minutes "${STALE_MINUTES:-20}" \
  --session-file "$RUN_DIR/.lock-session" ${TAKE[@]+"${TAKE[@]}"}
stage "Pull the latest checkpoint and logs"
STEP="$(hub pull --ckpt "$RUN_DIR/checkpoints" --run-dir "$RUN_DIR" | sed -n 's/.*resume step: //p')"
rm -f "$STOP" "$RUN_DIR/LOST_LOCK"
hub sync --ckpt "$RUN_DIR/checkpoints" --run-dir "$RUN_DIR" --session-file "$RUN_DIR/.lock-session" \
  --interval "${SYNC_INTERVAL:-300}" --stop-file "$STOP" &
SYNC_PID=$!
finish() {
  local rc=$?
  touch "$STOP"
  stage "Final upload (checkpoint, logs)"
  wait "$SYNC_PID" || true
  hub release --session-file "$RUN_DIR/.lock-session" || true
  stage "Exit $rc"
}
trap finish EXIT

if [[ ! -f "$WARM/config.json" ]] && ! hub get --path "warmstart/$TAG/merged" --local "$WARM"; then
  stage "Warm start: scripted correct runs from the 900 training labels"
  skyrl_py -m rlm_training.final.scripted build --train "$DATA/train.jsonl" \
    --out "$RUN_DIR/warmstart/examples.jsonl" --next-per-run "$NEXT_PER_RUN" ${BUILD[@]+"${BUILD[@]}"}
  skyrl_py -m rlm_training.final.warmstart train --examples "$RUN_DIR/warmstart/examples.jsonl" \
    --model "$BASE" --out "$RUN_DIR/warmstart/adapter" --rank "$LORA_RANK" --alpha "$LORA_ALPHA"
  skyrl_py -m rlm_training.final.warmstart merge --model "$BASE" --adapter "$RUN_DIR/warmstart/adapter" \
    --out "$WARM"
  hub put --path "warmstart/$TAG/adapter" --local "$RUN_DIR/warmstart/adapter"
  hub put --path "warmstart/$TAG/merged" --local "$WARM"
fi

for EVAL in base warmstart; do
  if [[ ",${SKIP_EVALS:-}," == *",$EVAL,"* ]]; then stage "Skip the $EVAL eval (SKIP_EVALS)"; continue; fi
  if hub get --path "evals/$TAG/$EVAL.json" --local "$RUN_DIR/evals/$EVAL.json"; then continue; fi
  stage "Pre-GRPO eval on all 100 validation rows: $EVAL"
  MODEL="$BASE"; [[ "$EVAL" == warmstart ]] && MODEL="$WARM"
  MODEL_PATH="$MODEL" DATA="$DATA" RUN_DIR="$RUN_DIR" \
    bash RLM-training/final/scripts/train_final.sh --eval-only "$EVAL"
  hub put --path "evals/$TAG/$EVAL.json" --local "$RUN_DIR/evals/$EVAL.json"
  pkill -f "ray::|raylet|gcs_server|vllm" || true; sleep 10  # free the GPU for the next job
done

if [[ -n "$STEP" && "$STEP" != 0 ]]; then
  stage "GRPO: resuming from global_step_$STEP"
  EVAL_BEFORE_TRAIN=false
else
  stage "GRPO: fresh start from the warm-start model"
  EVAL_BEFORE_TRAIN=true
fi
MODEL_PATH="$WARM" DATA="$DATA" RUN_DIR="$RUN_DIR" EVAL_BEFORE_TRAIN="$EVAL_BEFORE_TRAIN" \
  bash RLM-training/final/scripts/train_final.sh &
TRAIN_PID=$!
while kill -0 "$TRAIN_PID" 2>/dev/null; do
  if [[ -f "$RUN_DIR/LOST_LOCK" ]]; then
    stage "Someone took over the lock; stopping training"
    pkill -f "ray::|raylet|gcs_server|vllm|rlm_training.train" || true
    exit 1
  fi
  sleep 30
done
wait "$TRAIN_PID"
grep -E "Successfully loaded dataloader state|Loading optim from|Resuming from" \
  "$PROJECT_DIR/outputs/train.log" | head -5 || true
PYTHONPATH="$TRAINING_DIR" "$PY" -m rlm_training.final.monitor report "$RUN_DIR"
