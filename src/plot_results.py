"""Regenerate evaluation tables and figures from explicitly selected run folders.

All evaluation folders in one invocation must share a split, episode seed list,
environment protocol, and PPO settings. Budgets remain separate table rows.
Training curves use exploratory episode logs; their timestamps currently have
rollout-level precision. No smoothing is applied to evaluation curves.
"""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from textwrap import fill

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


LABELS = {"single": "Single frame", "history": "Four-frame history",
          "repeated": "Repeated current frame", "shuffled": "Shuffled history"}


def read_rows(path):
    with Path(path).open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_rows(path, rows):
    with Path(path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def protocol(manifest):
    """Condition and training seed are interventions/replications, not settings."""
    train_config = dict(manifest["train_config"])
    train_config.pop("env_config", None)  # Resolved values, not machine-local path.
    environment = manifest["environment"]
    source = manifest["source_sha256"]
    return {
        "env_config": manifest["env_config"],
        "train_config": train_config, "eval_split": manifest["eval_split"],
        "episode_seeds": manifest["episode_seeds"],
        "action_selection": manifest["action_selection"],
        "action_vectors": environment["action_vectors"],
        "action_labels": environment["action_labels"],
        "observation": environment["observation"],
        "scenario_sha256": manifest["scenario_sha256"],
        "source_sha256": {name: source[name] for name in ("env.py", "wrappers.py", "model.py")},
        "shuffle_seed": manifest["shuffle_seed"],
    }


def load_evaluations(paths):
    scores = []
    expected_protocol = None
    seen = set()
    for path in paths:
        path = Path(path)
        manifest = json.loads((path / "manifest.json").read_text())
        if manifest["status"] != "complete" or manifest["policy"] != "ppo":
            raise ValueError(f"Not a completed PPO evaluation: {path}")
        current = protocol(manifest)
        if expected_protocol is not None and current != expected_protocol:
            raise ValueError(f"Incompatible evaluation protocol: {path}; plot separately")
        expected_protocol = current
        rows = read_rows(path / "episodes.csv")
        if [int(r["eval_episode_seed"]) for r in rows] != manifest["episode_seeds"]:
            raise ValueError(f"Incomplete or mismatched episode seeds: {path}")
        condition = manifest["condition"]
        seed = int(manifest["training_seed"])
        decisions = int(manifest["checkpoint_decisions"])
        key = (condition, seed, decisions)
        if key in seen:
            raise ValueError(f"Duplicate condition/seed/budget: {key}")
        seen.add(key)
        for row in rows:
            if (row["condition"], int(row["training_seed"]),
                    int(row["checkpoint_decisions"]), row["eval_split"]) != (
                    condition, seed, decisions, manifest["eval_split"]):
                raise ValueError(f"Episode metadata differs from manifest: {path}")
            terminal = row["terminated"] == "True"
            truncated = row["truncated"] == "True"
            if terminal == truncated:
                raise ValueError(f"Invalid episode ending: {path}")
        returns = np.array([float(r["episode_return"]) for r in rows])
        if not len(returns) or not np.isfinite(returns).all():
            raise ValueError(f"Missing or non-finite returns: {path}")
        successes = [float(r["success"]) for r in rows if r["success"] != ""]
        scores.append({
            "condition": condition, "training_seed": seed, "checkpoint_decisions": decisions,
            "eval_split": manifest["eval_split"], "episodes": len(rows),
            "mean_return": float(returns.mean()),
            "episode_return_sample_sd": float(returns.std(ddof=1)) if len(rows) > 1 else "",
            "mean_episode_ticks": float(np.mean([float(r["episode_ticks"]) for r in rows])),
            "success_rate": float(np.mean(successes)) if successes else "",
            "checkpoint_sha256": manifest["checkpoint_sha256"], "evaluation_directory": str(path),
        })
    return scores, expected_protocol


def aggregate_scores(scores):
    groups = defaultdict(list)
    for score in scores:
        groups[(score["condition"], score["checkpoint_decisions"])].append(score)
    rows = []
    for (condition, decisions), group in sorted(groups.items()):
        means = np.array([s["mean_return"] for s in group])
        successes = [s["success_rate"] for s in group if s["success_rate"] != ""]
        rows.append({
            "condition": condition, "checkpoint_decisions": decisions,
            "eval_split": group[0]["eval_split"], "training_seeds": len(group),
            "seed_ids": ",".join(str(s["training_seed"]) for s in sorted(group, key=lambda s: s["training_seed"])),
            "episodes_per_seed": group[0]["episodes"], "mean_return": float(means.mean()),
            "training_seed_sample_sd": float(means.std(ddof=1)) if len(group) > 1 else "",
            "mean_episode_ticks": float(np.mean([s["mean_episode_ticks"] for s in group])),
            "mean_success_rate": float(np.mean(successes)) if successes else "",
        })
    return rows


def paired_scores(scores):
    groups = defaultdict(dict)
    for score in scores:
        groups[(score["checkpoint_decisions"], score["training_seed"])][score["condition"]] = score
    return [{"checkpoint_decisions": decisions, "training_seed": seed,
             "history_minus_single": group["history"]["mean_return"] - group["single"]["mean_return"]}
            for (decisions, seed), group in sorted(groups.items())
            if "history" in group and "single" in group]


HYPOTHESES = {
    "H1": ("history", "single"),
    "H2": ("history", "repeated"),
    "H3": ("history", "shuffled"),
}


def hypothesis_scores(scores):
    """Compare model-level means only within a matched training seed and budget."""
    groups = defaultdict(dict)
    for score in scores:
        key = (score["checkpoint_decisions"], score["training_seed"])
        if score["condition"] in groups[key]:
            raise ValueError(f"Duplicate condition/seed/budget: {key}")
        groups[key][score["condition"]] = score
    rows = []
    for (decisions, seed), group in sorted(groups.items()):
        for hypothesis, (method, control) in HYPOTHESES.items():
            if method not in group or control not in group:
                continue
            a, b = group[method], group[control]
            if a["episodes"] != b["episodes"] or a["eval_split"] != b["eval_split"]:
                raise ValueError("Hypothesis comparisons require matching evaluation protocols")
            rows.append({
                "hypothesis": hypothesis, "method": method, "control": control,
                "checkpoint_decisions": decisions, "training_seed": seed,
                "eval_split": a["eval_split"], "episodes_per_model": a["episodes"],
                "method_mean_return": a["mean_return"], "control_mean_return": b["mean_return"],
                "return_difference": a["mean_return"] - b["mean_return"],
                "success_rate_difference": a["success_rate"] - b["success_rate"]
                    if a["success_rate"] != "" and b["success_rate"] != "" else "",
            })
    return rows


def summarize_hypotheses(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["hypothesis"], row["checkpoint_decisions"])].append(row)
    summary = []
    for (hypothesis, decisions), group in sorted(groups.items()):
        differences = np.array([r["return_difference"] for r in group])
        summary.append({
            "hypothesis": hypothesis, "method": group[0]["method"], "control": group[0]["control"],
            "checkpoint_decisions": decisions, "eval_split": group[0]["eval_split"],
            "training_seed_pairs": len(group),
            "seed_ids": ",".join(str(r["training_seed"]) for r in group),
            "mean_return_difference": float(differences.mean()),
            "paired_training_seed_sample_sd": float(differences.std(ddof=1)) if len(group) > 1 else "",
            "interpretation": "Positive favours chronological history; preliminary, no significance test",
        })
    return summary


def plot_hypotheses(rows, output):
    """One figure per actual training budget; no invented learning curves."""
    for decisions in sorted({r["checkpoint_decisions"] for r in rows}):
        fig, ax = plt.subplots(figsize=(7.5, 4))
        available = [h for h in HYPOTHESES
                     if any(r["hypothesis"] == h and r["checkpoint_decisions"] == decisions for r in rows)]
        for index, hypothesis in enumerate(available):
            group = [r for r in rows if r["hypothesis"] == hypothesis and r["checkpoint_decisions"] == decisions]
            values = [r["return_difference"] for r in group]
            offsets = np.linspace(-0.08, 0.08, len(values)) if len(values) > 1 else [0]
            ax.scatter(index + np.array(offsets), values, s=35, zorder=3)
            ax.errorbar(index, np.mean(values),
                        yerr=np.std(values, ddof=1) if len(values) > 1 else None,
                        fmt="k_", capsize=5, markersize=18)
        ax.axhline(0, color="gray", linewidth=1)
        ax.set_xticks(range(len(available)),
                      [f"{h}\nHistory minus {HYPOTHESES[h][1]}" for h in available])
        ax.set(ylabel="Paired difference in mean evaluation return",
               title=f"{decisions:,} decisions; points = training-seed pairs")
        ax.grid(axis="y", alpha=0.2)
        fig.text(0.5, 0.01, "Positive favours history. Error bars: ±1 paired seed SD, only when n ≥ 2.",
                 ha="center", fontsize=8)
        fig.tight_layout(rect=(0, 0.04, 1, 1))
        fig.savefig(output / f"hypothesis_comparison_{decisions}.png", dpi=180)
        fig.savefig(output / f"hypothesis_comparison_{decisions}.pdf")
        plt.close(fig)


def save_figure(fig, output, name):
    fig.tight_layout()
    fig.savefig(output / f"{name}.png", dpi=180)
    fig.savefig(output / f"{name}.pdf")
    plt.close(fig)


def plot_evaluation(scores, summary, output):
    fig, ax = plt.subplots(figsize=(7, 4))
    for condition in sorted({s["condition"] for s in scores}):
        group = [r for r in summary if r["condition"] == condition]
        x = [r["checkpoint_decisions"] for r in group]
        means = np.array([r["mean_return"] for r in group])
        line, = ax.plot(x, means, marker="o", label=LABELS.get(condition, condition))
        # Only shade budgets with at least two independently trained models.
        sd = np.array([r["training_seed_sample_sd"] if r["training_seeds"] > 1
                       else np.nan for r in group], dtype=float)
        ax.fill_between(x, means - sd, means + sd, color=line.get_color(), alpha=0.15)
        for seed in sorted({s["training_seed"] for s in scores if s["condition"] == condition}):
            points = sorted([s for s in scores if s["condition"] == condition and s["training_seed"] == seed],
                            key=lambda s: s["checkpoint_decisions"])
            ax.plot([s["checkpoint_decisions"] for s in points], [s["mean_return"] for s in points],
                    color=line.get_color(), linewidth=0.8, alpha=0.35, marker=".")
    ax.set(xlabel="Training decisions", ylabel="Mean evaluation episode return",
           title=f"{scores[0]['eval_split'].capitalize()} evaluation (shading: ±1 training-seed SD)")
    ax.grid(alpha=0.2)
    ax.legend()
    save_figure(fig, output, "evaluation_curve")

    # Require a common budget and identical seed IDs for a direct comparison.
    conditions = sorted({s["condition"] for s in scores})
    budgets = [{s["checkpoint_decisions"] for s in scores if s["condition"] == c} for c in conditions]
    common = set.intersection(*budgets)
    for decisions in sorted(common, reverse=True):
        groups = [[s for s in scores if s["condition"] == c and s["checkpoint_decisions"] == decisions]
                  for c in conditions]
        if any({s["training_seed"] for s in g} != {s["training_seed"] for s in groups[0]} for g in groups):
            continue
        fig, ax = plt.subplots(figsize=(7, 4))
        for index, group in enumerate(groups):
            means = [s["mean_return"] for s in group]
            ax.scatter([index] * len(means), means, alpha=0.7)
            ax.errorbar(index, np.mean(means),
                        yerr=np.std(means, ddof=1) if len(means) > 1 else None,
                        fmt="k_", capsize=6, markersize=18)
        ax.set_xticks(range(len(conditions)), [fill(LABELS.get(c, c), width=16) for c in conditions])
        ax.set(ylabel="Mean return per trained model", title=f"{decisions:,} decisions; mean ±1 training-seed SD")
        ax.grid(axis="y", alpha=0.2)
        save_figure(fig, output, "checkpoint_comparison")
        return decisions
    return None


def plot_training(paths, output, window):
    fig, ax = plt.subplots(figsize=(7, 4))
    for path in paths:
        path = Path(path)
        rows = read_rows(path / "training_episodes.csv")
        if not rows:
            raise ValueError(f"No completed training episodes: {path}")
        x = np.array([int(r["decisions"]) for r in rows])
        y = np.array([float(r["episode_return"]) for r in rows])
        if not np.isfinite(y).all() or np.any(np.diff(x) < 0):
            raise ValueError(f"Invalid training log: {path}")
        width = min(window, len(y))
        smooth = np.convolve(y, np.ones(width) / width, mode="valid")
        ax.plot(x[width - 1:], smooth, label=path.name)
    ax.set(xlabel="Training decisions (rollout-level timestamps)", ylabel="Training episode return",
           title=f"Exploratory training curves (trailing mean, up to {window} episodes)")
    ax.grid(alpha=0.2)
    ax.legend()
    save_figure(fig, output, "training_curve")


def plot_results(evaluations, output, training=(), window=20):
    if not evaluations and not training:
        raise ValueError("Supply evaluation or training directories")
    if window < 1:
        raise ValueError("Smoothing window must be positive")
    scores, agreed_protocol = load_evaluations(evaluations)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    comparison_budget = None
    if scores:
        summary = aggregate_scores(scores)
        write_rows(output / "seed_scores.csv", scores)
        write_rows(output / "results_table.csv", summary)
        paired = paired_scores(scores)
        if paired:
            write_rows(output / "paired_differences.csv", paired)
        hypotheses = hypothesis_scores(scores)
        if hypotheses:
            write_rows(output / "hypothesis_differences.csv", hypotheses)
            write_rows(output / "hypothesis_summary.csv", summarize_hypotheses(hypotheses))
            plot_hypotheses(hypotheses, output)
        comparison_budget = plot_evaluation(scores, summary, output)
    if training:
        plot_training(training, output, window)
    metadata = {
        "evaluation_directories": [str(p) for p in evaluations],
        "training_directories": [str(p) for p in training], "protocol": agreed_protocol,
        "comparison_budget": comparison_budget,
        "evaluation_smoothing": "none; each checkpoint is a measured point",
        "evaluation_shading": "±1 sample SD of trained-model episode means; absent for one seed",
        "training_smoothing_window": window,
        "hypothesis_comparisons": {h: {"method": a, "control": b} for h, (a, b) in HYPOTHESES.items()},
        "notes": "Single evaluated checkpoints are points, not evidence of learning. "
                 "Training curves retain rollout-level timestamp precision. "
                 "Tables keep budgets separate; compare matched seed IDs and budgets. "
                 "Partial final seed lists must be disclosed. No significance test is performed.",
    }
    (output / "plot_manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Results written to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluations", nargs="+", default=[], help="Explicit evaluation run directories")
    parser.add_argument("--training", nargs="+", default=[], help="Optional training run directories")
    parser.add_argument("--output", required=True, help="New figure/table directory")
    parser.add_argument("--window", type=int, default=20, help="Training-only trailing mean window")
    args = parser.parse_args()
    plot_results(args.evaluations, args.output, args.training, args.window)


if __name__ == "__main__":
    main()
