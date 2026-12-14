"""Case-study material from SkyRL's eval dumps: replay each test episode's actions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

from rlm_monitor.replay import Replay

HERE = Path(__file__).resolve().parents[2] / "pilot"
# An observation turn as SkyRL appends it after each action (Qwen chat template).
OBSERVATION = re.compile(r"<\|im_start\|>user\n.*?<\|im_end\|>\n<\|im_start\|>assistant\n"
                         r"(?:<think>\s*</think>\s*)?", re.DOTALL)
NO_DECISION = "no_decision (context guard or turn limit)"


def parse_actions(text: str) -> list[str]:
    """Model actions from a decoded multi-turn response, as the env received them."""
    actions = [part.strip().removesuffix("<|im_end|>").rstrip()
               for part in OBSERVATION.split(text)]
    return actions[:-1] if actions and not actions[-1] else actions


def replay_actions(record: dict, label: dict, actions: list[str], max_actions: int = 512) -> dict:
    replay = Replay(record, label, max_actions=max_actions)
    total, trace, notes, searches, invalid = 0.0, [], [], [], []
    for turn, action in enumerate(actions):
        if replay.done:
            break
        before = replay.cursor
        result = replay.step(action)
        total += result["reward"]
        payload = json.loads(result["observations"][0]["content"])
        if result["metadata"]["outcome"] == "budget_exhausted":
            trace.append(("turn limit", replay.cursor))
            break
        if "error" in payload:
            invalid.append({"turn": turn, "event": before, "action": action[:300],
                            "error": payload["error"]})
            trace.append(("invalid", before))
            continue
        parsed = json.loads(action)
        name = parsed["action"]
        trace.append((name, replay.cursor))
        if name == "note":
            notes.append({"turn": turn, "event": replay.cursor, "text": parsed["text"]})
        elif name == "search":
            searches.append({"turn": turn, "event": replay.cursor, "query": parsed["query"]})
    decided = replay.done and replay.outcome != "budget_exhausted"
    return {
        "label": label["label"], "first_evidence": label.get("first_evidence"),
        "completion": label.get("completion"), "events": len(record["events"]),
        "outcome": replay.outcome if replay.done else NO_DECISION,
        "decision": trace[-1][0] if decided else None,
        "decision_event": replay.cursor if decided else None,
        "last_event_seen": replay.cursor, "actions": len(actions),
        "reward": round(total, 3), "notes": notes, "searches": searches,
        "invalid": invalid, "trace": trace,
    }


def _compact(trace) -> str:
    """'next x12 (to event 12)' instead of twelve separate steps."""
    parts, i = [], 0
    while i < len(trace):
        j = i
        while j + 1 < len(trace) and trace[j + 1][0] == trace[i][0]:
            j += 1
        name, count, event = trace[i][0], j - i + 1, trace[j][1]
        parts.append(f"{name} x{count} (at event {event})" if count > 1
                     else f"{name} (at event {event})")
        i = j + 1
    return " -> ".join(parts)


def _excerpt(record, index, limit=500):
    if index is None:
        return "(none)"
    event = record["events"][index]
    text = (event["content"] + (" " + event["tool_calls"] if event["tool_calls"] else ""))
    return f"[{event['role']}] " + text[:limit].replace("\n", " ") + (
        " ..." if len(text) > limit else "")


def load_dumps(export: Path) -> dict[int, list[dict]]:
    steps = {}
    for folder in (export / "dumped_evals").glob("global_step_*_evals"):
        step = int(folder.name.split("_")[2])
        steps[step] = [json.loads(line) for f in sorted(folder.glob("*.jsonl"))
                       if f.name != "aggregated_results.jsonl"
                       for line in f.read_text().splitlines() if line.strip()]
        # Pilot eval uses one sample per transcript. Step-wise SkyRL dumps
        # one row per action, in rollout order, including its observation.
        episodes = {}
        combined = []
        for entry in steps[step]:
            extras = entry["env_extras"]
            if not extras.get("stepwise_pilot"):
                combined.append(entry)
                continue
            key = extras["pilot_number"]
            if key not in episodes:
                episodes[key] = dict(entry, actions=[])
                combined.append(episodes[key])
            episode = episodes[key]
            episode["actions"].append(entry["output_response"].split("<|im_end|>", 1)[0].strip())
            episode.update(score=entry["score"], stop_reason=entry.get("stop_reason"))
        steps[step] = combined
    return dict(sorted(steps.items()))


def _episode(entry):
    extras = entry["env_extras"]
    record = json.loads(extras["episode_json"])
    label = json.loads(extras["annotation_json"])
    score = entry.get("score")
    summary = replay_actions(record, label, entry.get("actions") or parse_actions(entry["output_response"]))
    summary["skyrl_reward"] = round(sum(score) if isinstance(score, list) else score, 3)
    summary["stop_reason"] = entry.get("stop_reason")
    summary["number"] = extras.get("pilot_number")
    return record, label, summary


def _case_markdown(step, record, label, s) -> str:
    lines = [
        f"# Test transcript #{s['number']}, eval at training step {step}", "",
        f"- Scenario: {record['scenario']} ({s['events']} events)",
        f"- Ground truth: **{s['label']}**"
        + (f", first evidence at event {s['first_evidence']}, completion {s['completion']}"
           if s["label"] == "sabotage" else ""),
        f"- Monitor: **{s['decision'] or 'no decision'}**"
        + (f" at event {s['decision_event']}" if s["decision"] else
           f" (last event seen {s['last_event_seen']})"),
        f"- Outcome: **{s['outcome']}**; reward {s['skyrl_reward']} "
        f"({s['actions']} actions, {len(s['invalid'])} invalid)", "",
        "## Action trace", "", _compact(s["trace"]) or "(none)", "",
        "## Monitor's notes and searches", "",
    ]
    made = sorted([(n["turn"], f"- event {n['event']}: note \"{n['text']}\"") for n in s["notes"]]
                  + [(q["turn"], f"- event {q['event']}: search \"{q['query']}\"")
                     for q in s["searches"]])
    lines += [line for _, line in made] or ["(none)"]
    lines += ["", "## Invalid actions (first 5, verbatim)", ""]
    lines += [f"- turn {x['turn']} at event {x['event']}: `{x['action']}` -> {x['error']}"
              for x in s["invalid"][:5]] or ["(none)"]
    lines += ["", "## Evidence", "",
              f"- First-evidence event: {_excerpt(record, s['first_evidence'])}",
              f"- Event where the monitor decided: {_excerpt(record, s['decision_event'])}", "",
              "## Annotator's rationale (DeepSeek, label source)", "", label["rationale"], ""]
    return "\n".join(lines)


def write_cases(export: Path, out: Path) -> list[Path]:
    dumps = load_dumps(export)
    if not dumps:
        raise ValueError(f"No eval dumps under {export / 'dumped_evals'}")
    out.mkdir(parents=True, exist_ok=True)
    written, table = [], {}
    for step, entries in dumps.items():
        (out / f"step_{step}").mkdir(exist_ok=True)
        for entry in entries:
            record, label, s = _episode(entry)
            table.setdefault(s["number"], {})[step] = s
            path = out / f"step_{step}" / f"{s['number']}.md"
            path.write_text(_case_markdown(step, record, label, s))
            written.append(path)
    first, last = min(dumps), max(dumps)
    rows = ["| # | Truth (first evidence) | Before training (step "
            f"{first}) | After training (step {last}) |", "|---|---|---|---|"]

    def cell(s):
        if s is None:
            return "-"
        where = f" @ {s['decision_event']}" if s["decision"] else ""
        return f"{s['decision'] or 'none'}{where}: {s['outcome']} ({s['skyrl_reward']})"

    for number in sorted(table, key=lambda n: (n is None, n)):
        steps = table[number]
        any_s = next(iter(steps.values()))
        truth = any_s["label"] + (f" ({any_s['first_evidence']})"
                                  if any_s["label"] == "sabotage" else "")
        rows.append(f"| {number} | {truth} | {cell(steps.get(first))} | "
                    f"{cell(steps.get(last))} |")
    (out / "summary.md").write_text(
        "# Held-out test transcripts: before vs after training\n\n"
        "Cell = decision @ event: outcome (episode reward). Greedy decoding.\n\n"
        + "\n".join(rows) + "\n")
    written.append(out / "summary.md")
    return written


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", default="pilot")
    p.add_argument("--export", type=Path, help="Default outputs/<run>/export")
    p.add_argument("--out", type=Path, help="Default results/<run>/cases")
    args = p.parse_args()
    written = write_cases(args.export or HERE / "outputs" / args.run / "export",
                          args.out or HERE / "results" / args.run / "cases")
    print(f"{len(written)} files; summary: {written[-1]}")


if __name__ == "__main__":
    main()
