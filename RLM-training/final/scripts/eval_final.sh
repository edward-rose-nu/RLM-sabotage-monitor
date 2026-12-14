#!/usr/bin/env bash
# Score finished models on all 100 validation rows, no training:
#   setup -> data -> for each model: fetch (merge a GRPO checkpoint's LoRA into its
#   warm start) -> eval-only -> upload the eval JSON.
# Env: HF_REPO, HF_TOKEN; optional EVALS ("base step150"; "stepN" = run RUN_NAME's
#   checkpoint N), RUN_NAME (final, or tools/ask with TOOLS=1/ASK=1), LORA_RANK (32),
#   LORA_ALPHA (32), NEXT_PER_RUN (2), TOOLS, ASK, TOOL_DEMOS (these name the warm start),
#   PYTHON, SKIP_SETUP.
# Results: evals/$TAG/base.json (where run_final.sh looks for it) and
#   runs/$RUN_NAME/evals/val100_stepN.json.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TRAINING_DIR="$(dirname "$HERE")"
PROJECT_DIR="$(dirname "$TRAINING_DIR")"
cd "$PROJECT_DIR"
: "${HF_REPO:?Set HF_REPO}" "${HF_TOKEN:?Set HF_TOKEN}"
export HF_XET_HIGH_PERFORMANCE=1
# RLM mode: ASK=1 (tools plus the recursive ask) implies TOOLS=1 (read/search/note).
MODE=""; [[ "${TOOLS:-0}" == 1 ]] && MODE=tools; [[ "${ASK:-0}" == 1 ]] && MODE=ask
DEFAULT_RUN="${MODE:-final}"
RUN_NAME="${RUN_NAME:-$DEFAULT_RUN}"
PY="${PYTHON:-python3}"
RUN_DIR="$HERE/outputs/$RUN_NAME-eval"
DATA="$PROJECT_DIR/data/processed/mrt-monitor-1000"
BASE="$PROJECT_DIR/models/Qwen3.5-2B"
TAG="qwen3.5-2b-r${LORA_RANK:-32}-a${LORA_ALPHA:-32}-n${NEXT_PER_RUN:-2}"  # as in run_final.sh
STAGE=()
if [[ -n "$MODE" ]]; then DATA="$DATA-$MODE" STAGE=(--rlm "$MODE") TAG="$TAG-$MODE"; fi
if [[ -n "${TOOL_DEMOS:-}" ]]; then TAG="$TAG-d$(sha256sum "$PROJECT_DIR/$TOOL_DEMOS" | cut -c1-8)"; fi
WARM="$PROJECT_DIR/models/warm-$TAG"
mkdir -p "$RUN_DIR/logs"
exec > >(tee -a "$RUN_DIR/logs/eval_final.log") 2>&1
stage() { printf '\n=== [%s] %s\n' "$(date +%H:%M)" "$*"; }
hub() {
  PYTHONPATH="$TRAINING_DIR" UV_PYTHON_INSTALL_DIR="$PROJECT_DIR/.python" \
    uv run -q --isolated --no-project --python 3.12 --with 'huggingface_hub==1.32.0' \
    python -m rlm_training.final.hub --repo "$HF_REPO" --run "$RUN_NAME" "$@"
}
skyrl_py() {
  (cd "$PROJECT_DIR/SkyRL" && UV_PYTHON_INSTALL_DIR="$PROJECT_DIR/.python" \
    uv run --isolated --frozen --python 3.12 --extra fsdp --with-editable "$PROJECT_DIR" \
    --with-editable "$TRAINING_DIR" python "$@")
}

if [[ -z "${SKIP_SETUP:-}" ]]; then
  "$PY" -m pip install -q uv
  stage "Setup: Python 3.12, pinned SkyRL, Qwen3.5-2B"
  bash scripts/setup_dev.sh
  bash scripts/setup_skyrl.sh
  apt-get update -qq && apt-get install -y -qq build-essential libnuma-dev
  uvx --from 'huggingface-hub==1.32.0' hf download Qwen/Qwen3.5-2B --local-dir "$BASE"
  uvx --from 'huggingface-hub==1.32.0' hf download Qwen/Qwen3.5-0.8B \
    --include '*.json' --include '*.jinja' --include '*.txt'
fi
stage "Data: Zian's 1k set at 16384 tokens"
PYTHONPATH="$TRAINING_DIR" "$PY" -m rlm_training.final.scripted stage \
  --archive datasets/mrt-monitor-1000.zip --out "$DATA" ${STAGE[@]+"${STAGE[@]}"}

for EVAL in ${EVALS:-base step150}; do
  if [[ "$EVAL" == base ]]; then
    MODEL="$BASE" NAME=base REMOTE="evals/$TAG/base.json"
  elif [[ "$EVAL" =~ ^step([0-9]+)$ ]]; then
    STEP="${BASH_REMATCH[1]}" NAME="val100_$EVAL" REMOTE="runs/$RUN_NAME/evals/val100_$EVAL.json"
    MODEL="$PROJECT_DIR/models/$RUN_NAME-$EVAL"
    if [[ ! -f "$MODEL/config.json" ]]; then
      stage "Merge $RUN_NAME global_step_$STEP into the warm start"
      [[ -f "$WARM/config.json" ]] || hub get --path "warmstart/$TAG/merged" --local "$WARM"
      hub get --path "runs/$RUN_NAME/checkpoints/global_step_$STEP/policy/lora_adapter" \
        --local "$RUN_DIR/adapter-$EVAL"
      skyrl_py -m rlm_training.final.warmstart merge --model "$WARM" \
        --adapter "$RUN_DIR/adapter-$EVAL" --out "$MODEL"
    fi
  else
    echo "Unknown eval $EVAL (use base or stepN)" >&2; exit 1
  fi
  if hub get --path "$REMOTE" --local "$RUN_DIR/evals/$NAME.json"; then
    stage "Already on HF: $REMOTE"; continue
  fi
  stage "Eval on all 100 validation rows: $NAME"
  MODEL_PATH="$MODEL" DATA="$DATA" RUN_DIR="$RUN_DIR" \
    bash RLM-training/final/scripts/train_final.sh --eval-only "$NAME"
  hub put --path "$REMOTE" --local "$RUN_DIR/evals/$NAME.json"
  pkill -f "ray::|raylet|gcs_server|vllm" || true; sleep 10  # free the GPU for the next job
done
stage "Done: ${EVALS:-base step150}"
