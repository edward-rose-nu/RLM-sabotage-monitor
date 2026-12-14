# Colab GPU integration verification — 2026-11-01

A single synthetic-data GRPO training step completed successfully on Colab.
This verifies the training integration, not sabotage detection quality or convergence.

| Item | Observed result |
| --- | --- |
| Hardware | 1 × NVIDIA A100-SXM4-40GB; driver 580.82.07 |
| Training Python | 3.12.16 (separate from Colab notebook Python 3.13) |
| SkyRL commit | `cc4e3bbf766e2292a0f610dc923ca317f03eb12a` |
| Base checkpoint | `Qwen/Qwen3.5-0.8B`, text only, thinking disabled |
| Backend / algorithm | FSDP / GRPO, policy + frozen reference + vLLM rollout |
| Fixture | 8 train rows, 2 validation rows; one batch of 4 prompts × 2 samples |
| Process exit code | 0 |
| Global training step | 1 |
| Policy loss | −0.16051141917705536 |
| Gradient norm reported by trainer | 11.474004745483398 |
| Mean absolute raw advantage | 0.7071 |
| Mean rollout reward | −1.238125 |
| Checkpoint save | Completed, including policy, optimizer, trainer and dataloader state |
| Post-training policy → vLLM weight synchronization | Completed in 5.12 seconds |

The reported gradient norm is the trainer's metric; gradient clipping remains
configured at 1.0. Validation inference was disabled for this smoke. Most
rollouts still exhausted the 8-action smoke budget (75%); the remaining 25%
were false alarms. These are debugging observations from a tiny batch, not
held-out evaluation results.

## Bug found and fixed

The first GPU run exited normally and saved a checkpoint but had zero gradients.
SkyRL's detokenized actions included Qwen's terminal `<|im_end|>`, so strict JSON
parsing rejected every action with `Extra data`. Every rollout therefore received
−1.408, giving zero GRPO advantages.

`MonitorEnv.step` now removes only that terminal transport marker before passing
the action to the replay environment. It does not rewrite generated token IDs,
training log-probabilities, action semantics or rewards. Extra prose, multiple
JSON actions and fenced JSON remain invalid. The regression suite passes all
15 tests with the real SkyRL-Gym and CPU preflight dependencies installed.

The GPU launcher now uses `uv run --isolated --frozen --python 3.12` against
SkyRL's pinned lockfile. The console recipe disables optional Prometheus/GPU
scrapers whose endpoints were unavailable on this Colab runtime. Smoke mode
sets 900-second step and 300-second weight-sync timeouts.

## Reproduce

Follow the setup/backend cells in `training_pipeline.ipynb`, or the NVIDIA host instructions
in the README. After setup, run on the GPU host:

```bash
export MODEL_PATH="$PWD/models/Qwen3.5-0.8B"
bash scripts/train_remote.sh --smoke
```

The verified rerun additionally used
`trainer.ckpt_path=/content/RLM-monitor/checkpoints/gpu-smoke-fixed` to preserve
the initial failed experiment's checkpoint. It used the same timeout and
monitor settings now included in the launcher. First-time dependency installs
and Triton autotuning are separate from the training step and can take minutes.

During the interactive session, the final log was
`/content/rlm-gpu-smoke-fixed.log`; the checkpoint was
`/content/RLM-monitor/checkpoints/gpu-smoke-fixed/global_step_1/`.
Local evidence is retained in ignored `outputs/gpu-smoke-evidence.log` and
`outputs/colab-debug-session.ipynb`. These paths are not included in Git;
Colab's `/content` also disappears when the runtime is reclaimed. The checkpoint
is about 12 GB including optimizer state; it has not been downloaded locally.

This smoke test covered one synthetic training step on one GPU. The later
[real-data pilot](../RLM-training/pilot/results/pilot-16k/README.md) used offline
DeepSeek annotations and a held-out scenario. See the
[current project results](../README.md#what-changed-in-the-training-pilot) for the latest implementation.
