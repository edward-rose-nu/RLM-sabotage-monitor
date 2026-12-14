# Run the final training on Colab (`train_final.ipynb`)

Qwen3.5-2B with LoRA on Zian's 1k set. The run can span several Colab sessions and several people. Checkpoints, logs and evals live in the team's private Hugging Face repo (`HF_REPO` in the notebook).

## Take a turn

1. Open `train_final.ipynb` in Colab.
2. Key icon → add secret `HF_TOKEN` (your HF token with write access to the repo) → turn on **Notebook access**.
3. Runtime → Change runtime type → **A100** or **H100**.
4. Runtime → **Run all**. Leave the tab open.

The notebook downloads the latest checkpoint and continues from that step. A checkpoint is uploaded every 25 steps. If you stop, you lose at most the steps since the last checkpoint.

## Handing off

- **Stopping on purpose:** wait for a `[hub] global_step_N is in ...` line, then Runtime → Disconnect and delete runtime. The next person resumes at step N.
- **Lock:** `runs/<RUN_NAME>/LOCK.json` names who is training. The notebook refuses to start while someone else's heartbeat is less than 20 min old.
- **Your runtime died:** the lock goes stale after 20 min. Your next Run all takes it back once setup finishes (setup takes about 25 min). If someone else's session died, set `TAKEOVER_STALE_LOCK = True`.
- **Don't change** `LORA_RANK`, `LR`, the data or the GPU count mid-run. Resume does not check them.

## What you'll see

- `[monitor] step N | seconds | reward | alarm/finish/other | invalid/ep | varied groups`: one line per step for the first 40 steps. *Varied groups* is the share of transcripts whose 4 attempts scored differently. GRPO learns only from those.
- `!!!!! WARNING step 20/40`: nearly every group scored the same, or more than 90% of episodes ended with the same action. This is how the pilot collapsed. Stop the run and tell the team.
- `[eval]`: scores on the 30-row validation subset every 25 steps, and on all 100 rows at the end. Before GRPO starts, the untrained 2B and the warm start are each scored once on all 100 rows.
- At the end, `runs/<RUN_NAME>/evals/summary.md` (in the HF repo) holds the presentation table.

## Setup (once, by whoever owns the repo)

1. Create a private HF model repo that every teammate can write to (an HF organization works best).
2. Set `HF_REPO` in `train_final.ipynb` and commit.
3. Publish the code bundle the notebook downloads: `HF_TOKEN=... python3 RLM-training/final/scripts/publish_final.py --repo <HF_REPO>`. Re-run this after every code change, and only between runs.

## Resume test (before the real run)

1. Set `RUN_NAME = 'resume-test'`, `MAX_STEPS = 20` and `CKPT_INTERVAL = 10`, then Run all. Note the step-20 check and the seconds per step.
2. Runtime → Disconnect and delete runtime. Open a fresh one, set `MAX_STEPS = 22` and Run all.
3. Look for `[resume] resumed after global_step 20`, then `[resume] data position OK` at step 21. The second line checks the trained rows against a replay of the same-seed data order.
4. `runs/resume-test/evals/summary.md` gives seconds per step, projected hours and checkpoint size.
