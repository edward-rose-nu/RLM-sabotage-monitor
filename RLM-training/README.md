# RLM-training

GRPO training of Zian's RLM monitor, in two runs:

| Folder | Run | Data | Model |
|---|---|---|---|
| [final/](final/README.md) | **Final training run** (presentation numbers) | Zian's 1k set (900 train, 100 validation) | Qwen3.5-2B + LoRA |
| [pilot/](pilot/README.md) | Pilot run (collapsed; lessons applied to the final run) | Dylan's 25 DeepSeek annotations | Qwen3.5-0.8B |

```
RLM-training/
├── final/            final run: scripts, Colab notebook, outputs
├── pilot/            pilot run: scripts, Colab notebook, configs, data, results
├── rlm_training/     Python package
│   ├── env.py        environment with the context guard (both runs)
│   ├── context.py    token counting (both runs)
│   ├── train.py      SkyRL entrypoint and trainer hooks (both runs)
│   ├── final/        final-run code: scripted warm start, HF handoff, monitor
│   └── pilot/        pilot-run code: labels, data prep, plots, case studies
├── tests/            CPU tests (shared at top; final/ and pilot/ subfolders)
└── scripts/run_tests.sh
```

CPU tests for both runs: `bash RLM-training/scripts/run_tests.sh`

## Why Colab

The pinned SkyRL needs CUDA 13 (NVIDIA driver ≥ 580). Quest's docs list driver 570 (CUDA ≤ 12.8) on its GPU nodes, and Quest also needs an allocation and A100 queue time. Colab's A100 already passed Zian's GPU smoke test.

## Shared code

- `rlm_training/env.py`: `MonitorEnv` plus a context guard. When an episode runs out of context, SkyRL ends it silently with a reward near 0. That beats the −1 for a wrong call, so the model would learn to stall. The guard applies the −1.5 exhaustion penalty instead.
- Each action's prompt is bounded: the initial task, the latest action, its observation, the visible event index and the agent's note. Older events stay reachable through read and search.
- A valid `next` costs zero. Tool calls cost 0.001 and invalid actions 0.05, capped together at 0.2 per episode. A false or premature alarm scores −1.25, a miss −1, budget exhaustion −1.5.
- Change to Zian's code: `scripts/train_remote.sh` reads optional `TRAIN_MODULE`/`EXTRA_EDITABLE` variables (4 lines).
