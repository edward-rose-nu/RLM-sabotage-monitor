# Pilot run

Pilot GRPO training of Zian's RLM monitor on Dylan's 25 DeepSeek annotations (`pilot-ds-flash-v3`), Qwen3.5-0.8B. To run it, see [colab/README.md](colab/README.md).

## Results

[results/pilot-16k](results/pilot-16k/README.md): the run trained end to end, then collapsed to alarming on the first event (0/5 test transcripts correct). Plots, case studies, and why it happened. The [final run](../final/README.md) applies its lessons.

## Data

- Labels come from DeepSeek and are not human-reviewed. Runs with no visible attempt (#2, #8, #20) → benign. #25 → benign (`configs/label_overrides.json`).
- Test set: `bank_transfer_2` (#11–15).
- Transcripts whose correct call can't fit in the context budget are dropped (see `data/skyrl/manifest.json`). A 40 GB GPU gets 16k tokens → 14 train rows (1 benign). An 80 GB GPU gets 24k tokens → 18 train rows (3 benign).
- `pilot-16k` used the earlier full-history prompt; current code uses the bounded prompt in [../README.md](../README.md#shared-code).

## Files

- `scripts/run_all.sh`: everything the notebook runs. If the GPU runs out of memory, it retries with a smaller context budget.
- `scripts/train_pilot.sh`: Zian's launcher with the pilot settings.
- `scripts/prepare_data.sh`, `scripts/make_results.sh`: data and results (`../rlm_training/pilot/`: `prepare.py`, `labels.py`, `plots.py`, `cases.py`).
