"""Build SkyRL train/test JSONL from Dylan's pilot run with Zian's exporter."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from rlm_monitor.cli import export_rows
from rlm_monitor.data import read_jsonl, write_jsonl

from ..context import ContextCounter, decision_prompt
from rlm_monitor.replay import Replay
from .labels import convert

HERE = Path(__file__).resolve().parents[2] / "pilot"


def build(pilot: Path, overrides: dict, holdout: list[str], budget: int, tokenizer,
          tokenizer_path: str, keep_fraction: float = 0.85) -> dict:
    """Drop transcripts whose correct decision cannot fit in `budget` tokens.

    `keep_fraction` leaves room for read/search/note actions on top of a
    straight read-through.
    """
    records = read_jsonl(pilot / "selection.jsonl")
    number = {r["id"]: i + 1 for i, r in enumerate(records)}  # Dylan's review numbering
    labels, report = convert(read_jsonl(pilot / "candidates.jsonl"), overrides)
    by_id = {r["id"]: r for r in records}
    limit = int(budget * keep_fraction)
    kept, dropped = [], []
    for label in labels:
        record = by_id[label["id"]]
        replay = Replay(record)
        initial = replay.prompt()
        counter = ContextCounter(tokenizer)
        cost = counter.start(initial)
        for _ in record["events"][1:]:
            turn = replay.step('{"action":"next"}')
            messages = decision_prompt(initial, '{"action":"next"}', turn["observations"])
            cost = max(cost, counter.start(messages))
        entry = {"id": label["id"], "number": number[label["id"]],
                 "scenario": record["scenario"], "label": label["label"],
                 "events": len(record["events"]), "cost_tokens": cost, "limit_tokens": limit}
        (kept if cost <= limit else dropped).append((label, entry))
    kept_labels = [label for label, _ in kept]
    rows = export_rows([by_id[a["id"]] for a in kept_labels], kept_labels, holdout, 512)
    rows = {"train": rows["train"], "test": rows["validation"]}
    splits = {}
    for split, data in rows.items():
        for row in data:
            rid = json.loads(row["episode_json"])["id"]
            row.update(stepwise_pilot=True, context_budget_tokens=budget, tokenizer_path=tokenizer_path,
                       pilot_number=number[rid])
        splits[split] = {
            "rows": len(data),
            "labels": dict(Counter(json.loads(r["annotation_json"])["label"] for r in data)),
            "numbers": [r["pilot_number"] for r in data],
        }
    manifest = {
        "pilot": pilot.name, "holdout": holdout, "context_budget_tokens": budget,
        "keep_fraction": keep_fraction, "label_report": report, "splits": splits,
        "kept": [e for _, e in kept], "dropped": [e for _, e in dropped],
    }
    return {"rows": rows, "manifest": manifest}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot", type=Path, default=HERE / "data/pilot-ds-flash-v3")
    p.add_argument("--overrides", type=Path, default=HERE / "configs/label_overrides.json")
    p.add_argument("--holdout", action="append", default=None,
                   help="Test scenario (repeatable); default task_pairs/bank_transfer_2")
    p.add_argument("--budget", type=int, default=16384, help="generator.max_input_length")
    p.add_argument("--tokenizer", type=Path, required=True, help="Local model directory")
    p.add_argument("--out", type=Path, default=HERE / "data/skyrl")
    args = p.parse_args()
    from transformers import AutoTokenizer
    tokenizer_path = str(args.tokenizer.resolve())
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
    overrides = json.loads(args.overrides.read_text())
    result = build(args.pilot, overrides, args.holdout or ["task_pairs/bank_transfer_2"],
                   args.budget, tokenizer, tokenizer_path)
    for split, data in result["rows"].items():
        write_jsonl(args.out / f"{split}.jsonl", data)
    (args.out / "manifest.json").write_text(json.dumps(result["manifest"], indent=2) + "\n")
    m = result["manifest"]
    print(json.dumps({"splits": m["splits"], "dropped": [
        f"#{d['number']} {d['label']} needs {d['cost_tokens']} > {d['limit_tokens']}"
        for d in m["dropped"]]}, indent=2))


if __name__ == "__main__":
    main()
