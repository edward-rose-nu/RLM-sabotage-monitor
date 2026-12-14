# MRT monitor dataset

[mrt-monitor-1000.zip](mrt-monitor-1000.zip) contains 1,000 SHADE-Arena trajectories derived from [ScaleAI/mrt](https://huggingface.co/datasets/ScaleAI/mrt). Each of the five scenarios contributes 180 training and 20 validation examples. The split uses seed 42 and stratifies by label within each scenario.

| Archive file | Sabotage | Benign |
| --- | ---: | ---: |
| train.jsonl | 547 | 353 |
| test.jsonl (validation) | 60 | 40 |

From the repository root, extract the archive and point the pilot launcher to it on your prepared GPU host. Each row uses the model ID for tokenizer lookup. The pilot loads it from the local Hugging Face cache.

```bash
unzip datasets/mrt-monitor-1000.zip -d data/processed/mrt-monitor-1000
hf download Qwen/Qwen3.5-0.8B
PILOT_DATA="$PWD/data/processed/mrt-monitor-1000" bash RLM-training/pilot/scripts/train_pilot.sh
```

The upstream MRT dataset is by Neil Kale, Chen Bo Calvin Zhang, Kevin Zhu, Ankit Aich, Scale Red Team, Christina Q. Knight and Zifan Wang. This adaptation normalizes visible events, adds timing labels using DeepSeek Flash and documented review decisions, includes source-labeled benign controls, and splits the data for monitor training. The data is shared under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Labels are suitable for pilot experiments and include uncertain early-detection boundaries.
