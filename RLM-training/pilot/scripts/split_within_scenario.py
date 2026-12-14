"""Split an exported SkyRL pilot 90/10 within each scenario and preserve label proportions."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random

from rlm_monitor.data import read_jsonl, write_jsonl
from rlm_monitor.preflight import validate_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    source, dest = args.source, args.destination
    manifest = json.loads((source / "manifest.json").read_text())
    groups = defaultdict(lambda: defaultdict(list))
    rows = read_jsonl(source / "train.jsonl") + read_jsonl(source / "test.jsonl")
    validate_rows(rows, 512)
    for row in rows:
        episode = json.loads(row["episode_json"])
        label = json.loads(row["annotation_json"])["label"]
        groups[episode["scenario"]][label].append((episode["id"], row))

    rng = random.Random(args.seed)
    splits = {"train": [], "test": []}
    for scenario, labels in sorted(groups.items()):
        total = sum(map(len, labels.values()))
        if total < 2:
            raise ValueError(f"Need at least two trajectories for {scenario}")
        quota = min(total - 1, max(1, (total + 5) // 10))
        counts = {k: quota * len(v) // total for k, v in labels.items()}
        order = sorted(labels, key=lambda k: (-(quota * len(labels[k]) % total), k))
        for k in order[:quota - sum(counts.values())]:
            counts[k] += 1
        for k, pairs in sorted(labels.items()):
            pairs.sort(key=lambda pair: pair[0])
            rng.shuffle(pairs)
            for i, (_, row) in enumerate(pairs):
                row["split_strategy"] = "within_scenario_90_10"
                splits["test" if i < counts[k] else "train"].append(row)
    checks = [validate_rows(part, 512) for part in splits.values()]
    if checks[0][0] & checks[1][0] or checks[0][2] & checks[1][2] or checks[0][1] != checks[1][1]:
        raise ValueError("Invalid within-scenario split")
    dest.mkdir(parents=True, exist_ok=False)
    manifest.update(holdout=[], split_strategy="within_scenario_90_10", split_seed=args.seed, splits={})
    for name, part in splits.items():
        rng.shuffle(part)
        write_jsonl(dest / f"{name}.jsonl", part)
        manifest["splits"][name] = dict(rows=len(part), numbers=[r["pilot_number"] for r in part],
            labels=dict(Counter(json.loads(r["annotation_json"])["label"] for r in part)))
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
