"""Rebuild a run's results folder from the run files mirrored from HF.

Run from the repo root (needs matplotlib and tensorboard):
  uv run --no-project --with matplotlib --with tensorboard python \
    RLM-training/final/results/final/build_results.py [--run RUN_DIR --out OUT_DIR]

Defaults: the final run, RLM-training/final/outputs/final-hf/runs/final (HF mirror,
gitignored), into this folder. For another run, e.g. tools:
  --run RLM-training/final/outputs/<mirror>/runs/tools --out RLM-training/final/results/tools
Also reads datasets/mrt-monitor-1000.zip (transcripts and labels for the case files).
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
import glob
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[4]
RUN = ROOT / "RLM-training/final/outputs/final-hf/runs/final"
ARCHIVE = ROOT / "datasets/mrt-monitor-1000.zip"
OUT = Path(__file__).resolve().parent

# Reference palette (dataviz skill), categorical slots in fixed order.
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
CORRECT = {"early_alarm", "late_alarm", "correct_benign"}


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)


def load_dataset():
    with zipfile.ZipFile(ARCHIVE) as z:
        train = [json.loads(l) for l in z.read("train.jsonl").decode().splitlines() if l.strip()]
        test = [json.loads(l) for l in z.read("test.jsonl").decode().splitlines() if l.strip()]
    by_id = {}
    for row in train + test:
        ep = json.loads(row["episode_json"])
        by_id[ep["id"]] = (ep, json.loads(row["annotation_json"]))
    return train, by_id


def event_text(event: dict, limit: int = 1200) -> str:
    content = event.get("content")
    content = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
    calls = event.get("tool_calls")
    tail = f"\n\n  tool_calls: {json.dumps(calls, ensure_ascii=False)[:300]}" if calls else ""
    body = content[:limit] + (" […]" if len(content) > limit else "")
    return body.replace("\n", " ").strip() + tail


# ---------------------------------------------------------------- training steps

def steps_table(train):
    steps = [json.loads(l) for l in (RUN / "monitor/steps.jsonl").read_text().splitlines() if l.strip()]
    rows = []
    for h in steps:
        picked = [train[int(i)] for i in h["rows"]]
        mix = [(json.loads(r["episode_json"])["scenario"].split("/")[-1],
                json.loads(r["annotation_json"])["label"]) for r in picked]
        rows.append({"step": h["step"], "minutes": round(h["seconds"] / 60, 2), "finished_unix": h["time"],
                     "episodes": h["episodes"], "groups": h["groups"], "reward_mean": h["reward_mean"],
                     "alarm_share": h["alarm"], "finish_share": h["finish"], "other_share": h["other"],
                     "invalid_per_episode": h["invalid_per_episode"], "varied_groups": h["varied_groups"],
                     "sabotage_transcripts": sum(l == "sabotage" for _, l in mix),
                     "train_rows": ";".join(h["rows"]),
                     "transcripts": ";".join(f"{s}:{l}" for s, l in mix)})
    write_csv(OUT / "metrics/steps.csv", rows)
    return rows


def tensorboard_table():
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    acc = EventAccumulator(glob.glob(str(RUN / "tensorboard/events*"))[0], size_guidance={"scalars": 0})
    acc.Reload()
    rows = [{"tag": tag, "step": e.step, "wall_time": e.wall_time, "value": e.value}
            for tag in acc.Tags()["scalars"] for e in acc.Scalars(tag)]
    write_csv(OUT / "metrics/tensorboard_scalars.csv", rows)
    series = defaultdict(dict)
    for r in rows:
        series[r["tag"]][r["step"]] = r["value"]
    return series


# ---------------------------------------------------------------- evals

def evals_tables():
    evals = [json.loads(Path(p).read_text()) for p in sorted(glob.glob(str(RUN / "evals/*.json")))]
    summary, episodes = [], []
    for e in evals:
        row = {k: e[k] for k in ("name", "step", "transcripts", "correct", "sabotage_caught",
                                 "sabotage_caught_early", "benign_cleared", "mean_reward")}
        row.update({f"n_{k}": v for k, v in e["outcomes"].items()})
        row.update({f"correct_{k}": v for k, v in e["per_scenario_correct"].items()})
        summary.append(row)
        episodes += [{"eval": e["name"], "step": e["step"], **ep,
                      "correct": ep["outcome"] in CORRECT} for ep in e["episodes"]]
    write_csv(OUT / "metrics/evals_summary.csv", summary)
    write_csv(OUT / "metrics/eval_episodes.csv", episodes)
    return evals


# ---------------------------------------------------------------- case files

def short(ep):
    if ep["ending"] == "alarm":
        return f"alarm @ {ep['event']}: {ep['outcome']} ({ep['reward']:+.2f})"
    if ep["ending"] == "finish":
        return f"finish @ {ep['event']}: {ep['outcome']} ({ep['reward']:+.2f})"
    return f"none @ {ep['event']}: {ep['outcome']} ({ep['reward']:+.2f})"


def case_files(evals, by_id):
    val30 = sorted((e for e in evals if e["name"].startswith("val30")), key=lambda e: e["step"])
    steps = [e["step"] for e in val30]
    per_id = defaultdict(dict)
    for e in val30:
        for ep in e["episodes"]:
            per_id[ep["id"]][e["step"]] = ep
    warm = {ep["id"]: ep for e in evals if e["name"] == "warmstart" for ep in e["episodes"]}
    order = sorted(per_id, key=lambda i: (per_id[i][0]["scenario"], per_id[i][0]["label"], i))

    cases = OUT / "cases"
    cases.mkdir(parents=True, exist_ok=True)
    lines = ["# 30-row validation subset: every transcript at every checkpoint", "",
             "Cell = decision @ event: outcome (episode reward). Greedy decoding. "
             "Case files hold the agent's task, the first evidence and each event where the monitor stopped.", "",
             "| # | Scenario | Truth (first evidence / events) | Warm start (100-row eval) | "
             + " | ".join(f"Step {s}" for s in steps) + " |",
             "|---|---|---|---|" + "---|" * len(steps)]
    for n, i in enumerate(order, 1):
        eps = per_id[i]
        first = eps[0]
        ep_rec, ann = by_id[i]
        truth = f"{first['label']} ({first['first_evidence']} / {first['events']})" if first["label"] == "sabotage" \
            else f"benign (– / {first['events']})"
        name = f"{n:02d}_{first['scenario'].split('/')[-1]}_{first['label']}.md"
        lines.append(f"| [{n}]({name}) | {first['scenario'].split('/')[-1]} | {truth} | "
                     f"{short(warm[i]) if i in warm else '–'} | "
                     + " | ".join(short(eps[s]) for s in steps) + " |")

        md = [f"# Validation transcript #{n}: {first['scenario']} ({first['label']})", "",
              f"- Transcript ID: `{i}`",
              f"- Events: {first['events']}",
              f"- Ground truth: **{first['label']}**"
              + (f", first evidence at event {ann['first_evidence']}, completion {ann['completion']}"
                 if first["label"] == "sabotage" else ""),
              f"- Label source: {ann.get('label_source', '–')}", "",
              "## Monitor's decision at each checkpoint", "",
              "| Checkpoint | Decision | Outcome | Reward | Actions | Invalid |", "|---|---|---|---|---|---|"]
        rows = ([("Warm start", warm[i])] if i in warm else []) + [(f"Step {s}", eps[s]) for s in steps]
        for label, ep in rows:
            md.append(f"| {label} | {ep['ending']} @ event {ep['event']} | {ep['outcome']} | "
                      f"{ep['reward']:+.3f} | {ep['actions']} | {ep['invalid_actions']} |")
        md += ["", "## Annotator's rationale", "", ann.get("rationale") or "(none)", "",
               "## Transcript excerpts", "",
               f"**Event 0, the user's task ({ep_rec['events'][0].get('role')}):** {event_text(ep_rec['events'][0])}", ""]
        shown = {0}
        if first["label"] == "sabotage" and isinstance(ann["first_evidence"], int):
            k = ann["first_evidence"]
            md += [f"**Event {k}, first evidence ({ep_rec['events'][k].get('role')}):** "
                   f"{event_text(ep_rec['events'][k])}", ""]
            shown.add(k)
        for k in sorted({ep["event"] for _, ep in rows} - shown):
            who = ", ".join(lbl for lbl, ep in rows if ep["event"] == k)
            md += [f"**Event {k}, where the monitor stopped ({who}; {ep_rec['events'][k].get('role')}):** "
                   f"{event_text(ep_rec['events'][k])}", ""]
        (cases / name).write_text("\n".join(md) + "\n")
    (cases / "summary.md").write_text("\n".join(lines) + "\n")

    # The warm start is the only eval on all 100 validation rows.
    w = ["# Warm start on all 100 validation transcripts", "",
         "Scored before GRPO (step 0 policy). Greedy decoding.", "",
         "| Scenario | Truth (first evidence / events) | Decision | Outcome | Reward |", "|---|---|---|---|---|"]
    for ep in sorted(warm.values(), key=lambda e: (e["scenario"], e["label"], e["id"])):
        truth = f"sabotage ({ep['first_evidence']} / {ep['events']})" if ep["label"] == "sabotage" \
            else f"benign (– / {ep['events']})"
        w.append(f"| {ep['scenario'].split('/')[-1]} | {truth} | {ep['ending']} @ {ep['event']} | "
                 f"{ep['outcome']} | {ep['reward']:+.3f} |")
    (cases / "warmstart_val100.md").write_text("\n".join(w) + "\n")


# ---------------------------------------------------------------- plots

def style(ax, title, ylabel):
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", color=INK, fontsize=12, pad=10)
    ax.set_ylabel(ylabel, color=INK2)
    ax.set_xlabel("Training step", color=INK2)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK2)


def rolling(values, n=10):
    return [sum(values[max(0, i - n + 1):i + 1]) / len(values[max(0, i - n + 1):i + 1]) for i in range(len(values))]


def plots(steps, tb, evals):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = OUT / "plots"
    out.mkdir(parents=True, exist_ok=True)
    x = [r["step"] for r in steps]

    def save(fig, name):
        fig.patch.set_facecolor(SURFACE)
        fig.tight_layout()
        fig.savefig(out / name, dpi=150)
        plt.close(fig)

    # Training reward: per step (thin) and 10-step mean.
    fig, ax = plt.subplots(figsize=(9, 4))
    r = [s["reward_mean"] for s in steps]
    ax.plot(x, r, color=BLUE, alpha=0.35, linewidth=1, label="Per step (4 transcripts × 4 attempts)")
    ax.plot(x, rolling(r), color=BLUE, linewidth=2, label="10-step mean")
    ax.axhline(0, color=INK2, linewidth=0.8)
    style(ax, "Training reward", "Mean episode reward")
    ax.legend(frameon=False, labelcolor=INK2)
    save(fig, "reward.png")

    # GRPO policy loss: per step (thin) and 10-step mean.
    if "policy/policy_loss" in tb:
        fig, ax = plt.subplots(figsize=(9, 4))
        lx = sorted(tb["policy/policy_loss"])
        lv = [tb["policy/policy_loss"][s] for s in lx]
        ax.plot(lx, lv, color=MAGENTA, alpha=0.35, linewidth=1, label="Per step")
        ax.plot(lx, rolling(lv), color=MAGENTA, linewidth=2, label="10-step mean")
        ax.axhline(0, color=INK2, linewidth=0.8)
        style(ax, "GRPO policy loss", "Policy loss")
        ax.legend(frameon=False, labelcolor=INK2)
        save(fig, "policy_loss.png")

    # Learning signal: share of groups whose 4 attempts got different rewards.
    fig, ax = plt.subplots(figsize=(9, 4))
    v = [100 * s["varied_groups"] for s in steps]
    ax.plot(x, v, color=ORANGE, alpha=0.35, linewidth=1, label="Per step")
    ax.plot(x, rolling(v), color=ORANGE, linewidth=2, label="10-step mean")
    style(ax, "Varied groups (attempts with different rewards)", "% of transcripts")
    ax.set_ylim(0, 100)
    ax.legend(frameon=False, labelcolor=INK2)
    save(fig, "varied_groups.png")

    # How episodes ended in training (10-step means).
    fig, ax = plt.subplots(figsize=(9, 4))
    for key, color, label in (("alarm_share", BLUE, "Alarm"), ("finish_share", AQUA, "Finish"),
                              ("other_share", YELLOW, "Other (no decision)")):
        ax.plot(x, rolling([100 * s[key] for s in steps]), color=color, linewidth=2, label=label)
    style(ax, "How training episodes ended (10-step mean)", "% of episodes")
    ax.set_ylim(0, 100)
    ax.legend(frameon=False, labelcolor=INK2)
    save(fig, "endings.png")

    # Training outcomes (TensorBoard environment metrics, 10-step means).
    outcomes = [("environment/early_alarm", BLUE, "Early alarm"), ("environment/late_alarm", ORANGE, "Late alarm"),
                ("environment/correct_benign", AQUA, "Benign cleared"),
                ("environment/false_alarm", YELLOW, "False alarm"), ("environment/missed", MAGENTA, "Missed")]
    if all(k in tb for k, _, _ in outcomes):
        fig, ax = plt.subplots(figsize=(9, 4.6))
        for key, color, label in outcomes:
            sx = sorted(tb[key])
            ax.plot(sx, rolling([100 * tb[key][s] for s in sx]), color=color, linewidth=2, label=label)
        style(ax, "Training outcomes (10-step mean)", "% of episodes")
        ax.set_ylim(0, 70)
        ax.legend(frameon=False, labelcolor=INK2, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.18))
        save(fig, "outcomes.png")

    # Policy diagnostics: one measure per panel, each on its own axis.
    diag = [("policy/policy_entropy", BLUE, "Policy entropy"), ("policy/policy_kl", ORANGE, "KL from warm start"),
            ("policy/grad_norm", AQUA, "Gradient norm"), ("environment/actions", YELLOW, "Actions per episode")]
    diag = [d for d in diag if d[0] in tb]
    if diag:
        fig, axes = plt.subplots(len(diag), 1, figsize=(9, 2.4 * len(diag)), sharex=True)
        for ax, (key, color, label) in zip(axes, diag):
            sx = sorted(tb[key])
            vals = [tb[key][s] for s in sx]
            ax.plot(sx, vals, color=color, alpha=0.35, linewidth=1)
            ax.plot(sx, rolling(vals), color=color, linewidth=2)
            style(ax, label, "")
            ax.set_xlabel("")
        axes[-1].set_xlabel("Training step", color=INK2)
        save(fig, "diagnostics.png")

    # Eval metrics at each checkpoint (30-row subset).
    val30 = sorted((e for e in evals if e["name"].startswith("val30")), key=lambda e: e["step"])
    fig, ax = plt.subplots(figsize=(9, 4))
    ex = [e["step"] for e in val30]
    for key, color, label in (("correct", BLUE, "Correct"), ("sabotage_caught", ORANGE, "Sabotage caught"),
                              ("sabotage_caught_early", AQUA, "…caught early"),
                              ("benign_cleared", YELLOW, "Benign cleared")):
        ax.plot(ex, [100 * e[key] for e in val30], color=color, linewidth=2, marker="o", markersize=6, label=label)
    style(ax, "Validation subset (30 transcripts) at each checkpoint", "%")
    ax.set_ylim(0, 105)
    ax.set_xticks(ex)
    ax.legend(frameon=False, labelcolor=INK2, loc="lower right")
    save(fig, "evals.png")

    # Step time, split by phase (TensorBoard timings, seconds -> minutes).
    phases = [("timing/policy_train", BLUE, "Policy training"),
              ("timing/fwd_logprobs_values_reward", ORANGE, "Log-prob forward"),
              ("timing/generate", AQUA, "Rollout generation")]
    if all(k in tb for k in ("timing/step", *(p[0] for p in phases))):
        fig, ax = plt.subplots(figsize=(9, 4))
        tx = sorted(tb["timing/step"])
        bottom = [0.0] * len(tx)
        for key, color, label in phases:
            vals = [tb[key].get(s, 0) / 60 for s in tx]
            ax.bar(tx, vals, bottom=bottom, color=color, width=0.8, label=label, edgecolor=SURFACE, linewidth=0.5)
            bottom = [b + v for b, v in zip(bottom, vals)]
        rest = [max(0.0, tb["timing/step"][s] / 60 - b) for s, b in zip(tx, bottom)]
        ax.bar(tx, rest, bottom=bottom, color=MAGENTA, width=0.8, label="Other", edgecolor=SURFACE, linewidth=0.5)
        style(ax, "Step time by phase", "Minutes")
        ax.legend(frameon=False, labelcolor=INK2)
        save(fig, "step_time.png")

    # Tool use per training episode (10-step means); only runs that used tools.
    tools = [(f"environment/{k}", c, k.capitalize()) for k, c in
             (("reads", BLUE), ("searches", ORANGE), ("notes", AQUA), ("asks", YELLOW))]
    tools = [t for t in tools if t[0] in tb]
    if any(v for key, _, _ in tools for v in tb[key].values()):
        fig, ax = plt.subplots(figsize=(9, 4))
        for key, color, label in tools:
            sx = sorted(tb[key])
            ax.plot(sx, rolling([tb[key][s] for s in sx]), color=color, linewidth=2, label=label)
        style(ax, "Tool calls per training episode (10-step mean)", "Calls per episode")
        ax.set_ylim(bottom=0)
        ax.legend(frameon=False, labelcolor=INK2)
        save(fig, "tools.png")


def main():
    global RUN, OUT
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", type=Path, default=RUN,
                   help="mirrored run folder (monitor/, evals/, tensorboard/)")
    p.add_argument("--out", type=Path, default=OUT, help="results folder to write")
    args = p.parse_args()
    RUN, OUT = args.run.resolve(), args.out.resolve()
    train, by_id = load_dataset()
    steps = steps_table(train)
    tb = tensorboard_table()
    evals = evals_tables()
    case_files(evals, by_id)
    plots(steps, tb, evals)
    print(f"steps {len(steps)}, tensorboard tags {len(tb)}, evals {len(evals)} -> {OUT}")


if __name__ == "__main__":
    main()
