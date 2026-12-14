# Final training run

Qwen3.5-2B with LoRA, SkyRL GRPO, on Zian's 1k set. To run it, see [colab/README.md](colab/README.md).

## Settings

- Model: Qwen3.5-2B with LoRA (rank 32, alpha 32, LR 1e-5; `LORA_RANK`, `LORA_ALPHA`, `LR`).
- Data: `datasets/mrt-monitor-1000.zip` (900 train, 100 validation), prepared at 16,384 tokens. The budget is fixed: any other budget changes the data.
- One epoch: 225 steps of 4 transcripts × 4 attempts.
- **Warm start:** scripted correct runs from the training labels, stepped through the real environment so the prompts match GRPO. Sabotage runs send `next` up to the first evidence, then `alarm`. Benign runs read to the end, then `finish`. All 547 alarm and 353 finish decisions are kept, plus 2 `next` decisions per run (1,797). The LoRA trained on these is merged into the base model. SkyRL's FSDP backend rejects `lora.init_adapter_path` (Megatron only), so GRPO trains a fresh LoRA on the merged model. Step 0 equals the warm start, and the KL reference (how far training may drift) is the warm-start model.
- **Evals:** the untrained 2B and the warm start on all 100 validation rows before GRPO. A fixed 30-row subset (3 per scenario × label) every 25 steps, and all 100 at the end. Greedy decoding.
- **Handoff:** checkpoints, logs and a lock go to a private HF repo. Resume uses SkyRL's `resume_mode=latest`.
- **Collapse check:** one `[monitor]` line per step for the first 40 steps. Warnings fire at steps 20 and 40.

## RLM runs (`TOOLS=1`, `ASK=1`)

The same pipeline in one of two modes:

| Switch | Monitor gets | Default `RUN_NAME` |
|---|---|---|
| none | the final run's prompt and actions | `final` |
| `TOOLS=1` | a prompt saying earlier events leave its view, so `read`/`search`/`note` are its memory; tool demonstrations in the warm start | `tools` |
| `ASK=1` | everything in `TOOLS=1`, plus `ask`, one recursive call | `ask` |

`run_final.sh` refuses either switch with `RUN_NAME=final`, so an RLM run can't resume the final run's checkpoints.

- **`ask` (`ASK=1` only):** `{"action":"ask","from":5,"to":12,"question":"..."}` sends event 0 (the user's request), visible events 5–12 (each shortened to 4,000 characters, so one long tool output cannot crowd out the rest; up to 24,000 in all) and the question to a fresh call of the policy model. Its prompt (`ASK_SYSTEM_PROMPT`) asks for facts (who did what, with which tools, recipients and amounts), not verdicts: the monitor decides. It returns the answer (up to 1,500 characters) as the observation. It never sees future events or labels. It costs 0.001, like `read`/`search`/`note`. The sub-call's tokens are not trained. Code: `ask_messages` in `src/rlm_monitor/replay.py`, and `PilotGenerator._setup_env_extras` in `../rlm_training/train.py`, which follows SkyRL's `examples/train/rlm`.
- **Prompt:** rows are staged with `--rlm tools` or `--rlm ask`, which picks the system prompt (`SYSTEM_PROMPTS` in `src/rlm_monitor/replay.py`). Rows staged without it keep the old prompt and have no `ask`, so the final run's checkpoints evaluate exactly as before.
- **Warm start:** `TOOL_DEMOS=datasets/tool-demos/<file>.jsonl` mixes tool use into the scripted runs (`publish_final.py` bundles that folder). The file format is in the docstring of `../rlm_training/final/scripted.py`. Each demonstration step runs at its event, before `next` or the decision there; `ask` steps carry the answer to show, and each one also becomes a helper example (kind `answer`): the sub-call prompt with that answer as target, so the warm start teaches the policy to answer its own asks the way the demonstrations do. (Warm-start "action accuracy" for `answer` is exact match on the whole answer, so expect it near 0%; watch the loss.) A run whose step fails (a future event, past the decision point) is skipped. `ask` steps need `ASK=1`. The build report counts tool steps per label: keep the rates similar for sabotage and benign, or tool use will give away the label. The warm-start cache key includes the mode (`-tools` or `-ask`) and a hash of the demonstrations file.
- **Speed:** `MICRO_BATCH` (default 1) sets sequences per GPU pass. Try 4 in a short run before a full one; if it runs out of memory, use 2.
- **Tool use** is logged per step (`monitor/tools_per_episode`, `environment/{reads,searches,notes,asks}`) and per eval (`tool_counts`).

Final evals without training: `scripts/eval_final.sh` (default `EVALS="base step150"`) merges a checkpoint's LoRA into its warm start and scores it on all 100 validation rows.

## Files

| File | What it does |
|---|---|
| `colab/train_final.ipynb` | The notebook teammates run |
| `scripts/run_final.sh` | Everything the notebook runs: lock, setup, data, warm start, evals, GRPO, report |
| `scripts/train_final.sh` | SkyRL settings (env vars above) |
| `scripts/eval_final.sh` | 100-row evals of finished checkpoints and the untrained model |
| `scripts/publish_final.py` | Uploads the code bundle to the HF repo |
| `../rlm_training/final/scripted.py` | Data staging, 30-row subset, scripted runs |
| `../rlm_training/final/warmstart.py` | Supervised LoRA + merge |
| `../rlm_training/final/hub.py` | HF checkpoints, logs and lock |
| `../rlm_training/final/monitor.py` | Per-step collapse check, eval summary, report |
| `outputs/<RUN_NAME>/` | Local run folder (not in Git; synced to HF) |
