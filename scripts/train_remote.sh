#!/usr/bin/env bash
# Run on a prepared Linux/CUDA SkyRL host. This does not submit a remote job.
set -euo pipefail
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SKYRL_DIR="${SKYRL_DIR:-$PROJECT_DIR/SkyRL}"
MODE=train
case "${1:-}" in
  --preflight|--backend-preflight|--smoke) MODE="${1#--}"; shift ;;
esac
if [[ "$MODE" != preflight ]]; then
  if [[ "$(uname -s)" != Linux ]] || ! command -v nvidia-smi >/dev/null; then
    printf 'Run GPU modes on a Linux NVIDIA host. Use --preflight for CPU checks.\n' >&2
    exit 1
  fi
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
fi
MODEL_PATH="${MODEL_PATH:-Qwen/Qwen3.5-0.8B}"
NUM_GPUS="${NUM_GPUS:-1}"
if [[ -d "$MODEL_PATH" ]]; then
  MODEL_PATH="$(cd "$MODEL_PATH" && pwd)"
fi
if [[ "$MODE" != train ]]; then
  if [[ -z "${TRAIN_DATA:-}" && -z "${VAL_DATA:-}" ]]; then
    bash "$PROJECT_DIR/scripts/dev.sh" -m rlm_monitor.preflight \
      --make-fixture "$PROJECT_DIR/outputs/preflight-data"
    TRAIN_DATA="$PROJECT_DIR/outputs/preflight-data/train.jsonl"
    VAL_DATA="$PROJECT_DIR/outputs/preflight-data/validation.jsonl"
  fi
fi
TRAIN_DATA="${TRAIN_DATA:-$PROJECT_DIR/data/processed/skyrl/train.jsonl}"
VAL_DATA="${VAL_DATA:-$PROJECT_DIR/data/processed/skyrl/validation.jsonl}"
for DATA_FILE in "$TRAIN_DATA" "$VAL_DATA"; do
  if [[ ! -f "$DATA_FILE" ]]; then
    printf 'Missing data file: %s. Export reviewed data first, or use --preflight.\n' "$DATA_FILE" >&2
    exit 1
  fi
done
TRAIN_DATA="$(cd "$(dirname "$TRAIN_DATA")" && pwd)/$(basename "$TRAIN_DATA")"
VAL_DATA="$(cd "$(dirname "$VAL_DATA")" && pwd)/$(basename "$VAL_DATA")"
if [[ ! -f "$SKYRL_DIR/skyrl/train/config/config.py" ]]; then
  printf 'Missing SkyRL checkout. Run bash scripts/setup_skyrl.sh first.\n' >&2
  exit 1
fi
mkdir -p "$PROJECT_DIR/outputs"
cd "$SKYRL_DIR"
ARGS=(
  data.train_data="['$TRAIN_DATA']" \
  data.val_data="['$VAL_DATA']" \
  environment.env_class=rlm_monitor \
  trainer.policy.model.path="$MODEL_PATH" \
  trainer.policy.language_model_only=true \
  trainer.ref.language_model_only=true \
  trainer.algorithm.advantage_estimator=grpo \
  trainer.algorithm.use_kl_loss=true \
  trainer.algorithm.use_kl_in_reward=false \
  trainer.critic.model.path=null \
  trainer.strategy=fsdp \
  trainer.policy.sequence_parallel_size=1 \
  trainer.placement.policy_num_nodes=1 \
  trainer.placement.colocate_all=true \
  trainer.placement.policy_num_gpus_per_node="$NUM_GPUS" \
  trainer.placement.ref_num_gpus_per_node="$NUM_GPUS" \
  generator.inference_engine.num_engines="$NUM_GPUS" \
  generator.inference_engine.tensor_parallel_size=1 \
  generator.inference_engine.backend=vllm \
  generator.inference_engine.language_model_only=true \
  generator.inference_engine.gpu_memory_utilization=0.4 \
  generator.inference_engine.enforce_eager=true \
  generator.inference_engine.max_num_seqs=4 \
  generator.inference_engine.max_num_batched_tokens=4096 \
  'generator.inference_engine.engine_init_kwargs={"max_model_len":8448}' \
  'generator.chat_template_kwargs={"enable_thinking":false}' \
  generator.batched=false \
  generator.max_turns=512 \
  generator.max_input_length=8192 \
  generator.sampling_params.max_generate_length=256 \
  generator.n_samples_per_prompt=2 \
  trainer.train_batch_size=4 \
  trainer.policy_mini_batch_size=4 \
  trainer.micro_train_batch_size_per_gpu=1 \
  trainer.micro_forward_batch_size_per_gpu=1 \
  trainer.gradient_checkpointing=true \
  trainer.bf16=true \
  trainer.max_prompt_length=4096 \
  trainer.epochs=1 \
  trainer.eval_batch_size=2 \
  trainer.ckpt_path="$PROJECT_DIR/checkpoints/replay-pilot" \
  trainer.resume_mode=none \
  trainer.logger=console \
  trainer.enable_ray_gpu_monitor=false \
  generator.inference_engine.enable_ray_prometheus_stats=false \
  trainer.project_name=rlm-monitor \
  trainer.run_name=replay-pilot
)
if [[ "$MODE" == smoke ]]; then
  # A real one-step GPU run on synthetic data; never a scientific result.
  ARGS+=(trainer.max_training_steps=1 trainer.eval_before_train=false
    trainer.step_timeout_s=900 trainer.weight_sync_timeout_s=300
    trainer.eval_interval=-1 trainer.ckpt_interval=1 generator.max_turns=8
    trainer.ckpt_path="$PROJECT_DIR/checkpoints/gpu-smoke" trainer.run_name=gpu-smoke)
fi
if [[ "$MODE" == preflight ]]; then
  cd "$PROJECT_DIR"
  export UV_CACHE_DIR="${UV_CACHE_DIR:-$PROJECT_DIR/.uv-cache}"
  export UV_PYTHON_INSTALL_DIR="$PROJECT_DIR/.python"
  export HF_DATASETS_CACHE="$PROJECT_DIR/.cache/datasets"
  export HF_HUB_OFFLINE=1
  export PYTHONPATH="$PROJECT_DIR/src:$SKYRL_DIR${PYTHONPATH:+:$PYTHONPATH}"
  # CPU-only dependencies match the referenced SkyRL lockfile. No Ray/torch/vLLM.
  uv run --isolated --no-project --python 3.12 \
    --with "$SKYRL_DIR/skyrl-gym" \
    --with 'datasets==5.0.1' --with 'transformers==5.16.1' \
    --with 'loguru==0.7.3' --with 'omegaconf==2.3.1' --with 'jinja2==3.1.6' \
    -m rlm_monitor.preflight --report "$PROJECT_DIR/outputs/preflight.json" \
    "${ARGS[@]}" "$@" 2>&1 | tee "$PROJECT_DIR/outputs/preflight.log"
elif [[ "$MODE" == backend-preflight ]]; then
  uv run --isolated --frozen --python 3.12 --extra fsdp --with-editable "$PROJECT_DIR" \
    -m rlm_monitor.preflight --backend-check \
    --report "$PROJECT_DIR/outputs/backend-preflight.json" \
    "${ARGS[@]}" "$@" 2>&1 | tee "$PROJECT_DIR/outputs/backend-preflight.log"
else
  # Install our adapter into the uv environment used by driver and Ray workers.
  # RLM-training/{pilot,final}/scripts/train_*.sh set TRAIN_MODULE and EXTRA_EDITABLE.
  EXTRA=()
  if [[ -n "${EXTRA_EDITABLE:-}" ]]; then EXTRA=(--with-editable "$EXTRA_EDITABLE"); fi
  uv run --isolated --frozen --python 3.12 --extra fsdp --with-editable "$PROJECT_DIR" \
    ${EXTRA[@]+"${EXTRA[@]}"} -m "${TRAIN_MODULE:-rlm_monitor.train}" "${ARGS[@]}" "$@" \
    2>&1 | tee "$PROJECT_DIR/outputs/$MODE.log"
fi
