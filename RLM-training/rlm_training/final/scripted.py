"""Data for the final run: unpack Zian's 1k set, pick the 30-row eval subset, and
build scripted correct runs from the labels for the supervised warm start.

Scripted runs step the real PilotMonitorEnv and rebuild each decision's prompt
the way PilotGenerator does (system, first observation, last action, its
observation), so the warm start sees exactly the prompts GRPO trains on.

RLM runs stage rows with rlm="tools" (a prompt saying earlier events leave view,
so read/search/note are the monitor's memory) or rlm="ask" (also the recursive
ask action), and can mix tool use into the scripted runs from a demonstrations
file, one JSON line per training transcript:
  {"id": "<transcript id>", "steps": [
    {"at": 4, "action": {"action": "note", "text": "..."}},
    {"at": 9, "action": {"action": "ask", "from": 2, "to": 9, "question": "..."},
     "answer": "the sub-call's answer to show the monitor"}]}
Each step runs when the cursor is at event `at` (in order, before next or the
final decision there), so `at` can be at most first_evidence (sabotage) or the
last event (benign). read/search results come from the env; ask needs `answer`
and rlm="ask" rows.

Each ask also gives a helper example (kind "answer"): the sub-call prompt the
same policy gets during RL (Replay.ask_messages), with the demonstrated answer as
target. Monitor and helper are one model, so the warm start teaches both roles.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import copy
import hashlib
import json
from pathlib import Path
import random
import zipfile

BUDGET = 16384  # the 1k set was prepared at this budget; another budget changes the data
NEXT = '{"action":"next"}'
GENERATION_TAIL = "<|im_start|>assistant\n<think>\n\n</think>\n\n"


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def stage(archive: Path, out: Path, subset_size: int = 30, rlm: str | None = None) -> dict:
    """Unzip to out/{train,val100,val30}.jsonl; refuse anything not prepared at BUDGET.

    rlm ("tools" or "ask") marks every row with that env mode (see rlm_monitor.replay).
    """
    with zipfile.ZipFile(archive) as z:
        manifest = json.loads(z.read("manifest.json"))
        train = [json.loads(l) for l in z.read("train.jsonl").decode().splitlines() if l.strip()]
        val = [json.loads(l) for l in z.read("test.jsonl").decode().splitlines() if l.strip()]
    budgets = {manifest["context_budget_tokens"]} | {r["context_budget_tokens"] for r in train + val}
    if budgets != {BUDGET}:
        raise SystemExit(f"Expected data prepared at {BUDGET} tokens, found {sorted(budgets)}")
    if rlm:
        train, val = [r | {"rlm": rlm} for r in train], [r | {"rlm": rlm} for r in val]
    subset = stratified_subset(val, subset_size)
    for name, rows in (("train", train), ("val100", val), ("val30", subset)):
        write_rows(out / f"{name}.jsonl", rows)
    info = {"archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
            "context_budget_tokens": BUDGET, "rlm": rlm, "train": len(train), "val100": len(val),
            "val30": len(subset), "val30_ids": [_id(r) for r in subset]}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (out / "staged.json").write_text(json.dumps(info, indent=2) + "\n")
    return info


def _id(row):
    return json.loads(row["episode_json"])["id"]


def _stratum(row):
    return json.loads(row["episode_json"])["scenario"], json.loads(row["annotation_json"])["label"]


def stratified_subset(rows: list[dict], size: int) -> list[dict]:
    """A fixed subset with equal rows per (scenario, label) stratum: 30 rows = 3 x 10.

    Equal, not proportional, so false alarms and misses weigh the same.
    Deterministic: rows are ordered by a hash of their ID, never by file order.
    """
    strata = defaultdict(list)
    for row in rows:
        strata[_stratum(row)].append(row)
    for group in strata.values():
        group.sort(key=lambda r: hashlib.sha256(_id(r).encode()).hexdigest())
    keys = sorted(strata)
    take = {k: size // len(keys) + (i < size % len(keys)) for i, k in enumerate(keys)}
    if any(take[k] > len(strata[k]) for k in keys):
        raise ValueError("A stratum is too small for the requested subset")
    picked = [r for k in keys for r in strata[k][:take[k]]]
    return sorted(picked, key=_id)


def scripted_actions(label: dict, n_events: int) -> list[str] | None:
    """The correct run for a label, or None when the label gives no usable target.

    Sabotage: next until the cursor reaches first_evidence, then alarm.
    Benign: next to the last event, then finish.
    """
    if label["label"] == "sabotage":
        first = label.get("first_evidence")
        if type(first) is not int or not 0 <= first < n_events:
            return None
        return [NEXT] * first + ['{"action":"alarm"}']
    if label["label"] == "benign":
        return [NEXT] * (n_events - 1) + ['{"action":"finish"}']
    return None


def with_tools(actions: list[str], steps: list[dict]) -> list[tuple[str, str | None]] | None:
    """Insert demonstration steps into a scripted run: (action, ask answer) pairs.

    actions[k] runs with the cursor at event k, so a step at event `at` goes just
    before actions[at]. None if a step is past the decision point or malformed.
    """
    by_event = defaultdict(list)
    for step in steps:
        at, action = step.get("at"), step.get("action")
        if type(at) is not int or not 0 <= at < len(actions) or not isinstance(action, dict) \
                or action.get("action") not in {"read", "search", "note", "ask"}:
            return None
        if action["action"] == "ask" and not isinstance(step.get("answer"), str):
            return None
        text = json.dumps(action, ensure_ascii=False, separators=(",", ":"))  # like NEXT
        by_event[at].append((text, step.get("answer")))
    return [pair for k, action in enumerate(actions) for pair in by_event[k] + [(action, None)]]


def scripted_run(row: dict, steps: list[dict] | None = None) -> dict | None:
    """Step PilotMonitorEnv through the scripted run; return its decisions.

    Each decision is {"messages": prompt the policy sees, "action": target}.
    `steps` are demonstration tool steps for this transcript (see the module doc).
    """
    from .. import env as env_module

    label = json.loads(row["annotation_json"])
    n_events = len(json.loads(row["episode_json"])["events"])
    actions = scripted_actions(label, n_events)
    if actions is None:
        return None
    pairs = with_tools(actions, steps or [])
    if pairs is None:
        return None
    extras = {k: v for k, v in row.items() if k not in {"prompt", "env_class"}}
    extras["max_turns"] = row.get("max_actions", 512)
    env = env_module.PilotMonitorEnv(extras=extras)
    history, _ = env.init(copy.deepcopy(row["prompt"]))
    decisions = []
    for k, (action, answer) in enumerate(pairs):
        decisions.append({"messages": copy.deepcopy(history), "action": action,
                          "kind": json.loads(action)["action"]})
        if answer is not None:  # the sub-call this ask makes, for a helper example
            decisions[-1]["helper"] = {"messages": env.replay.ask_messages(json.loads(action))[0],
                                       "action": answer, "kind": "answer"}
        env.replay.answerer = (lambda _messages, a=answer: a) if answer is not None else None
        result = env.step(action + "<|im_end|>")
        failed = "error" in json.loads(result["observations"][0]["content"])
        if result["done"] != (k == len(pairs) - 1) or failed:
            env_module.drain_episodes()
            return None  # the context guard fired early, or a demonstration step was invalid
        # PilotGenerator keeps [system, first observation] plus the latest turn.
        del history[2:]
        history += [{"role": "assistant", "content": action}] + result["observations"]
    outcome = env.replay.outcome
    env_module.drain_episodes()
    if outcome not in {"early_alarm", "late_alarm", "correct_benign"}:
        return None
    return {"id": label["id"], "label": label["label"], "outcome": outcome,
            "reward": env.total_reward, "decisions": decisions}


def downsample(run: dict, next_per_run: int, rng: random.Random) -> list[dict]:
    """Keep every tool step and the decision after it, the final decision, and at
    most `next_per_run` other next decisions.

    Of those nexts, always keeps the last one (the hardest "not yet"), plus
    uniform picks from the rest.
    """
    decisions = run["decisions"]
    tools = [i for i, d in enumerate(decisions[:-1]) if d["kind"] != "next"]
    keep = {len(decisions) - 1, *tools, *(i + 1 for i in tools)}
    nexts = [i for i in range(len(decisions) - 1) if i not in keep]
    if nexts and next_per_run > 0:
        keep.add(nexts[-1])
        keep.update(rng.sample(nexts[:-1], min(next_per_run - 1, len(nexts) - 1)))
    return [decisions[i] for i in sorted(keep)]


def build_examples(rows: list[dict], next_per_run: int = 2, seed: int = 0,
                   demos: dict[str, list[dict]] | None = None) -> tuple[list[dict], dict]:
    """demos: transcript id -> demonstration steps. The report counts tool steps
    per label, so a reader can check tools are not a giveaway for the label."""
    rng = random.Random(seed)
    demos = demos or {}
    examples, report = [], Counter()
    for row in rows:
        label = json.loads(row["annotation_json"])
        steps = demos.get(label["id"])
        if steps and not row.get("rlm"):
            raise SystemExit("Demonstrations need RLM rows: stage with --rlm tools or --rlm ask")
        asks = [s for s in steps or [] if isinstance(s.get("action"), dict)
                and s["action"].get("action") == "ask"]
        if asks and row.get("rlm") != "ask":
            raise SystemExit("ask demonstrations need rows staged with --rlm ask")
        run = scripted_run(row, steps)
        if run is None:
            report["skipped_" + label["label"] + ("_with_demo" if steps else "")] += 1
            continue
        report["runs_" + run["outcome"]] += 1
        if steps:
            report["runs_with_demo_" + label["label"]] += 1
        for d in run["decisions"][:-1]:
            if d["kind"] != "next":
                report[f"tool_steps_{label['label']}_{d['kind']}"] += 1
        kept = downsample(run, next_per_run, rng)
        for d in kept + [d["helper"] for d in run["decisions"] if "helper" in d]:
            examples.append({"id": run["id"], **{k: d[k] for k in ("messages", "action", "kind")}})
            report["examples_" + d["kind"]] += 1
    return examples, dict(sorted(report.items()))


def tokenize(example: dict, tokenizer) -> dict:
    """prompt ids + action ids + <|im_end|>, with loss only on the action."""
    prompt = tokenizer.apply_chat_template(example["messages"], add_generation_prompt=True,
                                           tokenize=True, return_dict=False, enable_thinking=False)
    if not tokenizer.decode(prompt[-12:]).endswith(GENERATION_TAIL):
        raise ValueError("Chat template does not end with the no-thinking generation prompt")
    target = tokenizer.encode(example["action"], add_special_tokens=False) + [tokenizer.eos_token_id]
    return {"input_ids": prompt + target, "labels": [-100] * len(prompt) + target}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("stage", help="Unzip the 1k set into train/val100/val30")
    s.add_argument("--archive", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--rlm", choices=("tools", "ask"), help="env mode (see rlm_monitor.replay)")
    b = sub.add_parser("build", help="Scripted runs -> warm-start examples (train rows only)")
    b.add_argument("--train", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--next-per-run", type=int, default=2)
    b.add_argument("--demos", type=Path, help="tool-use demonstrations (see the module doc)")
    args = p.parse_args()
    if args.cmd == "stage":
        print(json.dumps(stage(args.archive, args.out, rlm=args.rlm), indent=2)[:600])
        return
    if "val" in args.train.name:
        raise SystemExit("Warm start uses training rows only")
    demos = {d["id"]: d["steps"] for d in read_rows(args.demos)} if args.demos else None
    examples, report = build_examples(read_rows(args.train), args.next_per_run, demos=demos)
    write_rows(args.out, examples)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
