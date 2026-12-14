"""Training curves from SkyRL's TensorBoard logs: reward, loss, outcomes, diagnostics."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parents[2] / "pilot"

# Reference palette from the dataviz skill (light surface), validated with
# validate_palette.js; low-contrast slots get a legend plus metrics.csv.
SURFACE, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]

OUTCOMES = [  # fixed slot order; each is a share of training rollouts
    ("Caught early", ["early_alarm"]),
    ("Caught late", ["late_alarm"]),
    ("Correctly cleared", ["correct_benign"]),
    ("False alarm", ["false_alarm"]),
    ("Missed", ["missed"]),
    ("Ran out of context or turns", ["context_exhausted", "budget_exhausted"]),
]
DIAGNOSTICS = [  # (title, metric tags summed)
    ("Invalid actions per episode", ["environment/invalid_actions"]),
    ("Read, search and note actions per episode",
     ["environment/reads", "environment/searches", "environment/notes"]),
    ("KL divergence from the starting model", ["policy/policy_kl"]),
    ("Gradient norm", ["policy/grad_norm"]),
]


def load_scalars(tb_dir: Path) -> dict[str, list[tuple[int, float]]]:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    merged: dict[str, dict[int, float]] = {}
    for events in sorted(Path(tb_dir).rglob("events.out.tfevents.*")):
        acc = EventAccumulator(str(events), size_guidance={"scalars": 0})
        acc.Reload()
        for tag in acc.Tags()["scalars"]:
            # TensorBoard stores float32; 7 significant digits is all it holds.
            merged.setdefault(tag, {}).update(
                {e.step: float(f"{e.value:.7g}") for e in acc.Scalars(tag)})
    return {tag: sorted(points.items()) for tag, points in merged.items()}


def _style():
    import os
    os.environ["MPLBACKEND"] = "Agg"  # Colab exports its notebook backend, absent here
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y",
        "axes.axisbelow": True,
        "grid.color": GRID, "grid.linewidth": 0.8, "xtick.color": MUTED, "ytick.color": MUTED,
        "xtick.labelcolor": INK2, "ytick.labelcolor": INK2, "axes.labelcolor": INK2,
        "text.color": INK, "font.size": 10, "legend.frameon": False,
        "font.family": "sans-serif",
    })
    return plt


def _titles(ax, title, subtitle):
    ax.set_title(title, loc="left", fontsize=12, color=INK, pad=22)
    ax.text(0, 1.02, subtitle, transform=ax.transAxes, fontsize=8.5, color=INK2, va="bottom")


def _line(ax, points, color, label=None):
    x, y = zip(*points)
    ax.plot(x, y, color=color, lw=2, solid_capstyle="round", solid_joinstyle="round",
            label=label, marker="o", ms=6, mec=SURFACE, mew=1.5)
    ax.annotate(f"{y[-1]:.3g}", (x[-1], y[-1]), xytext=(7, 0), textcoords="offset points",
                va="center", fontsize=9, color=INK2)


def _save(fig, path, written):
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    written.append(path)


def make_plots(scalars: dict, out: Path) -> list[Path]:
    plt = _style()
    out.mkdir(parents=True, exist_ok=True)
    written = []
    with (out / "metrics.csv").open("w", newline="") as stream:  # the table view
        writer = csv.writer(stream)
        writer.writerow(["step", "metric", "value"])
        for tag in sorted(scalars):
            writer.writerows((step, tag, value) for step, value in scalars[tag])
    written.append(out / "metrics.csv")

    reward = [("Training rollouts (mean)", "reward/avg_raw_reward"),
              ("Held-out test transcripts (greedy)", "eval/all/avg_score")]
    if any(scalars.get(tag) for _, tag in reward):
        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        for i, (label, tag) in enumerate(reward):
            if scalars.get(tag):
                _line(ax, scalars[tag], SERIES[i], label)
        ax.axhline(0, color=AXIS, lw=0.8)
        ax.set_xlabel("Training step")
        ax.set_ylabel("Mean reward per episode")
        _titles(ax, "Reward over training", "+1 early alarm or correct clear, +0.25 late alarm, "
                "penalties for wrong decisions and exhausted budgets")
        ax.legend(loc="lower right")
        _save(fig, out / "reward.png", written)

    if scalars.get("policy/policy_loss"):
        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        _line(ax, scalars["policy/policy_loss"], SERIES[0])
        ax.axhline(0, color=AXIS, lw=0.8)
        ax.set_xlabel("Training step")
        ax.set_ylabel("Policy loss")
        _titles(ax, "GRPO policy loss", "Loss on each training batch. Unlike supervised loss, "
                "GRPO loss need not fall; watch reward instead.")
        _save(fig, out / "loss.png", written)

    steps = sorted({s for _, keys in OUTCOMES for k in keys
                    for s, _ in scalars.get(f"environment/{k}", [])})
    if steps:
        fig, ax = plt.subplots(figsize=(7.5, 4.6))
        bottom = [0.0] * len(steps)
        for i, (label, keys) in enumerate(OUTCOMES):
            values = [100 * sum(dict(scalars.get(f"environment/{k}", [])).get(s, 0.0)
                                for k in keys) for s in steps]
            if any(values):
                ax.bar(steps, values, bottom=bottom, width=0.45, color=SERIES[i], label=label,
                       edgecolor=SURFACE, linewidth=1.5)
                bottom = [b + v for b, v in zip(bottom, values)]
        ax.set_ylim(0, 100)
        ax.set_xlabel("Training step")
        ax.set_ylabel("Share of training rollouts (%)")
        _titles(ax, "How training episodes ended", "Each bar is one training step's rollouts")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, fontsize=8.5)
        _save(fig, out / "outcomes.png", written)

    panels = [(title, tags) for title, tags in DIAGNOSTICS
              if any(scalars.get(t) for t in tags)]
    if panels:
        fig, axes = plt.subplots(2, 2, figsize=(9, 6), squeeze=False)
        for ax, (title, tags) in zip(axes.flat, panels):
            merged: dict[int, float] = {}
            for tag in tags:
                for step, value in scalars.get(tag, []):
                    merged[step] = merged.get(step, 0.0) + value
            _line(ax, sorted(merged.items()), SERIES[0])
            ax.set_title(title, loc="left", fontsize=10, color=INK)
            ax.set_xlabel("Training step")
        for ax in list(axes.flat)[len(panels):]:
            ax.set_visible(False)
        _save(fig, out / "diagnostics.png", written)
    plt.close("all")
    return written


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", default="pilot")
    p.add_argument("--tb", type=Path, help="TensorBoard dir (default outputs/<run>/tensorboard)")
    p.add_argument("--out", type=Path, help="Default results/<run>/plots")
    args = p.parse_args()
    tb = args.tb or HERE / "outputs" / args.run / "tensorboard"
    scalars = load_scalars(tb)
    if not scalars:
        raise SystemExit(f"No TensorBoard scalars under {tb}")
    for path in make_plots(scalars, args.out or HERE / "results" / args.run / "plots"):
        print(path)


if __name__ == "__main__":
    main()
