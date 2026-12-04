"""Regenerate the CS 7643 report figures from the tracked experiment CSVs."""
import csv
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
TRACES = ROOT / "results/experiments/tam_predict_seed0/traces"
OUTPUT = ROOT / "figures"


def rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def paired_returns():
    results = {
        (int(row["training_seed"]), row["condition"]): float(row["mean_return"])
        for row in rows(ROOT / "results/final_training/seed_results.csv")
    }
    seeds = (0, 1, 2)
    comparisons = ("single", "repeated", "shuffled")
    differences = [
        [results[seed, "history"] - results[seed, control] for control in comparisons]
        for seed in seeds
    ]

    fig, ax = plt.subplots(figsize=(6.4, 2.75), layout="constrained")
    ax.axvline(0, color="#57616b", linestyle="--", linewidth=1)
    for seed, offset, color, marker in zip(
        seeds, (-0.15, 0, 0.15), ("#176f9e", "#b34d12", "#087b61"), ("o", "s", "^")
    ):
        ax.scatter(differences[seed], [i + offset for i in range(3)],
                   color=color, marker=marker, s=39, label=f"Seed {seed}", zorder=3)
    ax.scatter([mean(values) for values in zip(*differences)], range(3),
               marker="D", facecolors="white", edgecolors="#151a20",
               s=42, linewidths=1.2, label="Mean", zorder=4)
    ax.set_yticks(range(3), ["H1 · Single frame", "H2 · Repeated frame", "H3 · Shuffled history"])
    ax.set_ylim(2.45, -0.45)
    ax.set_xlim(-0.14, 0.36)
    ax.set_xlabel("Mean held-out return difference (history − comparator)")
    ax.grid(axis="x", color="#e1e6ea")
    ax.set_axisbelow(True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, frameon=False)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.savefig(OUTPUT / "paired_hypothesis_returns.pdf")
    plt.close(fig)


def failed_episode():
    # The lowest-numbered failed episode in the history pilot.
    episode = min((row for row in rows(TRACES / "history_final_episodes.csv") if row["success"] == "0"),
                  key=lambda row: int(row["seed"]))
    trace = sorted((row for row in rows(TRACES / "history_final_actions.csv") if row["seed"] == episode["seed"]),
                   key=lambda row: int(row["decision"]))
    assert [row["action"] for row in trace] == episode["actions"].split()
    assert int(trace[-1]["ticks"]) == int(episode["episode_ticks"])
    assert abs(sum(float(row["reward"]) for row in trace) - float(episode["episode_return"])) < 1e-8

    labels = {"NOOP": "No action", "TURN_LEFT": "Turn left",
              "TURN_RIGHT": "Turn right", "ATTACK": "Fire"}
    colors = {"NOOP": "#57616b", "TURN_LEFT": "#087b61",
              "TURN_RIGHT": "#176f9e", "ATTACK": "#b34d12"}
    fig, ax = plt.subplots(figsize=(6.4, 2.55), layout="constrained")
    for y, (action, label) in enumerate(labels.items()):
        decisions = [int(row["decision"]) for row in trace if row["action"] == action]
        ax.scatter(decisions, [y] * len(decisions), color=colors[action], s=40, zorder=3)
    ax.set_yticks(range(len(labels)), labels.values())
    ax.set_xticks([int(row["decision"]) for row in trace])
    ax.set_ylim(-0.5, 3.5)
    ax.set_xlabel("Agent decision")
    ax.set_title(
        f"Failed history pilot episode {episode['seed']} · Return {float(episode['episode_return']):.3f}",
        loc="left", fontsize=11, pad=9
    )
    ax.grid(color="#e1e6ea")
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.savefig(OUTPUT / "pilot_failure_actions.pdf")
    plt.close(fig)


if __name__ == "__main__":
    OUTPUT.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42})
    paired_returns()
    failed_episode()
    print(f"Wrote both figures to {OUTPUT}")
