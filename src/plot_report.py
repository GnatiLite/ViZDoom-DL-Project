"""Make report figures from milestone CSVs without training or evaluating models.

Supports a milestone run folder or a ZIP containing eval_single.csv,
eval_history.csv, training_single.csv, and training_history.csv. Both evaluated
models must have the same budget, seed, split, and episode seed list. Training
curves are restricted to that budget and plotted once per rollout boundary.
"""
import argparse
import csv
import io
import json
from pathlib import Path
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, StrMethodFormatter
import numpy as np

from .plot_results import load_evaluations, read_rows, write_rows


COLORS = {"single": "#2563A6", "history": "#D86B24"}
LABELS = {"single": "Single frame", "history": "Four-frame history"}
OUTCOME_FIELDS = ("episode_return", "episode_decisions", "episode_ticks",
                  "terminated", "truncated", "kills", "health", "success", "end_reason")


def save_figure(fig, output, name):
    # Constrained layout is set when the figure is created.
    fig.savefig(output / f"{name}.png", dpi=240, bbox_inches="tight")
    fig.savefig(output / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def training_csv(path):
    path = Path(path)
    return path / "training_episodes.csv" if path.is_dir() else path


def load_data(source, single_training=None, history_training=None):
    source = Path(source)
    if source.is_file() and source.suffix.lower() == ".zip":
        data = {}
        with zipfile.ZipFile(source) as archive:
            for name in archive.namelist():
                key = Path(name).stem
                if key in ("eval_single", "eval_history", "training_single", "training_history") and name.endswith(".csv"):
                    if key in data:
                        raise ValueError(f"Duplicate CSV in archive: {key}")
                    data[key] = list(csv.DictReader(io.StringIO(archive.read(name).decode("utf-8-sig"))))
        expected = {"eval_single", "eval_history", "training_single", "training_history"}
        if data.keys() != expected:
            raise ValueError(f"Archive must contain {sorted(expected)}")
        return data
    if single_training is None:
        raise ValueError("For a milestone folder, supply --single-training with the original single-frame run")
    # Curated experiment bundles use explicit final-checkpoint folder names.
    suffix = "" if (source / "eval_single").is_dir() else "_final"
    single_eval = source / ("eval_single" + suffix)
    history_eval = source / ("eval_history" + suffix)
    # Preserve manifest/protocol validation for either folder layout.
    load_evaluations([single_eval, history_eval])
    return {
        "eval_single": read_rows(single_eval / "episodes.csv"),
        "eval_history": read_rows(history_eval / "episodes.csv"),
        "training_single": read_rows(training_csv(single_training)),
        "training_history": read_rows(training_csv(history_training if history_training else source / "train_history")),
    }


def prepare_data(data, window=20):
    if window < 1:
        raise ValueError("Training smoothing window must be positive")
    evaluation, trends, summary = {}, {}, []
    reference = None
    audit = {"training_rows_used": {}, "excluded_training_rows": {}, "last_completed_episode_decisions": {}}
    for condition in COLORS:
        rows = data["eval_" + condition]
        if not rows:
            raise ValueError("Evaluation CSVs cannot be empty")
        budgets = {int(r["checkpoint_decisions"]) for r in rows}
        seeds = {int(r["training_seed"]) for r in rows}
        splits = {r["eval_split"] for r in rows}
        episode_seeds = [int(r["eval_episode_seed"]) for r in rows]
        if (len(budgets) != 1 or len(seeds) != 1 or len(splits) != 1
                or len(set(episode_seeds)) != len(episode_seeds)
                or any(r["condition"] != condition for r in rows)):
            raise ValueError(f"Inconsistent evaluation metadata: {condition}")
        signature = (next(iter(budgets)), next(iter(seeds)), next(iter(splits)), episode_seeds)
        if reference is not None and reference != signature:
            raise ValueError("Models must share budget, training seed, split, and ordered episode seeds")
        reference = signature
        budget, seed, split, _ = signature
        returns = np.array([float(r["episode_return"]) for r in rows])
        ticks = np.array([int(r["episode_ticks"]) for r in rows])
        success = np.array([int(r["success"]) for r in rows])
        if (budget <= 0 or not np.isfinite(returns).all() or np.any(ticks <= 0)
                or not set(success) <= {0, 1}):
            raise ValueError(f"Invalid evaluation metrics: {condition}")
        evaluation[condition] = (returns, ticks, success)
        summary.append({"condition": LABELS[condition], "training_decisions": budget,
                        "training_seed": seed, "training_seeds": 1, "eval_split": split,
                        "evaluation_episodes": len(rows), "mean_return": float(returns.mean()),
                        "episode_return_sample_sd": float(returns.std(ddof=1)) if len(rows) > 1 else "",
                        "successes": int(success.sum()), "success_rate": float(success.mean()),
                        "mean_episode_ticks": float(ticks.mean())})
        all_rows = data["training_" + condition]
        tr = [r for r in all_rows if int(r["decisions"]) <= budget]
        if not tr:
            raise ValueError(f"No completed training episodes within the evaluated budget: {condition}")
        x = np.array([int(r["decisions"]) for r in tr])
        rewards = np.array([float(r["episode_return"]) for r in tr])
        successes = np.array([int(r["kills"]) > 0 for r in tr], dtype=float)
        lengths = np.array([int(r["episode_ticks"]) for r in tr])
        if np.any(np.diff(x) < 0) or not np.isfinite(rewards).all():
            raise ValueError(f"Invalid training log: {condition}")
        ends = np.r_[np.flatnonzero(np.diff(x)), len(x) - 1]
        trends[condition] = (
            x[ends], [rewards[max(0, i - window + 1):i + 1].mean() for i in ends],
            [successes[max(0, i - window + 1):i + 1].mean() for i in ends],
            [lengths[x == x[i]].mean() for i in ends],
        )
        audit["last_completed_episode_decisions"][condition] = int(x[-1])
        audit["training_rows_used"][condition] = len(tr)
        audit["excluded_training_rows"][condition] = len(all_rows) - len(tr)
    audit.update(training_decisions=budget, training_seed=seed, eval_split=split,
                 episode_seeds=episode_seeds, training_smoothing_window=window,
                 identical_episode_pairs=sum(all(a[f] == b[f] for f in OUTCOME_FIELDS)
                     for a, b in zip(data["eval_single"], data["eval_history"])),
                 compared_outcome_fields=list(OUTCOME_FIELDS),
                 limits="CSV outcomes do not establish identical actions or explain why policies tie.")
    return evaluation, trends, summary, audit


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#E4E7EB", linewidth=0.7)
    ax.set_axisbelow(True)


def training_axes(ax, budget):
    style(ax)
    ax.set_xlim(0, budget)
    ax.set_xticks(np.linspace(0, budget, 5))
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.set_xlabel("Training decisions")


def plot_report(source, output, single_training=None, history_training=None, window=20):
    data = load_data(source, single_training, history_training)
    evaluation, trends, summary, audit = prepare_data(data, window)
    budget = audit["training_decisions"]
    count = len(audit["episode_seeds"])
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    write_rows(output / "evaluation_summary.csv", summary)
    (output / "data_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    with plt.rc_context({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
                         "legend.fontsize": 9, "pdf.fonttype": 42, "savefig.dpi": 240}):
        fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.5), layout="constrained")
        for condition, (x, rewards, successes, _) in trends.items():
            axes[0].plot(x, rewards, color=COLORS[condition], label=LABELS[condition], linewidth=1.8)
            axes[1].plot(x, successes, color=COLORS[condition], linewidth=1.8)
        for ax in axes:
            training_axes(ax, budget)
        axes[0].set(title="A  Training reward", ylabel="Mean episode return")
        axes[1].set(title="B  Training success", ylabel="Successful episodes", ylim=(0, 1))
        axes[1].yaxis.set_major_formatter(PercentFormatter(1))
        axes[0].legend(frameon=False)
        save_figure(fig, output, "01_training_progress")

        fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.6), layout="constrained")
        for j, condition in enumerate(COLORS):
            returns, ticks, successes = evaluation[condition]
            for values, ax in ((returns, axes[0]), (ticks, axes[2])):
                for value in np.unique(values):
                    n = int(np.sum(values == value))
                    offsets = np.linspace(-0.12, 0.12, n) if n > 1 else [0]
                    ax.scatter(j + np.array(offsets), np.full(n, value), color=COLORS[condition], s=17, alpha=0.8)
            axes[0].scatter(j, returns.mean(), marker="D", color="black", s=28, zorder=5)
            axes[1].bar(j, successes.mean(), width=0.55, color=COLORS[condition], alpha=0.9)
            axes[1].text(j, successes.mean() + 0.025,
                         f"{successes.sum()}/{count}\n{successes.mean():.0%}", ha="center")
        for ax in axes:
            style(ax)
            ax.set_xticks([0, 1], ["Single\nframe", "Four-frame\nhistory"])
            ax.set_xlim(-0.5, 1.5)
        axes[0].set(title="A  Episode returns", ylabel="Undiscounted return")
        axes[1].set(title="B  Success rate", ylabel="Successful episodes", ylim=(0, 1.15))
        axes[1].yaxis.set_major_formatter(PercentFormatter(1))
        axes[2].set(title="C  Episode lengths", ylabel="Simulator tics")
        fig.suptitle(f"{audit['eval_split'].capitalize()} evaluation: {budget:,} decisions; {count} shared episodes per model", fontsize=11)
        save_figure(fig, output, "02_evaluation_comparison")

        fig, axes = plt.subplots(2, 1, figsize=(7.6, 4.8), sharex=True, layout="constrained")
        episode_seeds = np.array(audit["episode_seeds"])
        for condition in COLORS:
            axes[0].scatter(episode_seeds, evaluation[condition][0],
                s=25 if condition == "single" else 85,
                facecolors=COLORS[condition] if condition == "single" else "none",
                edgecolors=COLORS[condition], linewidths=1.3, label=LABELS[condition])
        difference = evaluation["history"][0] - evaluation["single"][0]
        axes[1].scatter(episode_seeds, difference, color="#414B57", s=25)
        axes[1].axhline(0, color="#414B57", linewidth=0.8, alpha=0.5)
        if np.all(difference == 0):
            axes[1].set_ylim(-0.1, 0.1)
        for ax in axes:
            style(ax)
        axes[0].set(title="A  Returns by shared episode seed", ylabel="Episode return")
        axes[0].legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
        axes[1].set(title=f"B  Paired differences: {np.count_nonzero(difference == 0)}/{count} are zero",
                    ylabel="History minus single", xlabel="Evaluation episode seed")
        save_figure(fig, output, "03_paired_episode_results")

        fig, ax = plt.subplots(figsize=(6.5, 3.5), layout="constrained")
        for condition, (x, _, _, lengths) in trends.items():
            ax.plot(x, lengths, label=LABELS[condition], color=COLORS[condition], linewidth=1.8)
        training_axes(ax, budget)
        ax.set(ylabel="Mean episode length (simulator tics)", title="Training episode length at logged decisions")
        ax.legend(frameon=False)
        save_figure(fig, output, "04_training_episode_length")
    captions = (
        f"# Report figure captions\n\nAll figures compare training seed {audit['training_seed']} "
        f"at {budget:,} decisions per condition. Evaluation uses {count} shared "
        f"{audit['eval_split']} episodes. This is a one-training-seed comparison.\n\n"
        f"## 01_training_progress\nTraining reward and success, smoothed with trailing means "
        f"over up to {window} completed episodes and displayed once per distinct logged decision. "
        "Legacy logs use rollout boundaries; new logs use exact episode-end decisions. Episode logs alone do not prove training reached the checkpoint budget. Training beyond the matched budget "
        "is excluded. These are training-policy metrics, not checkpoint evaluation curves.\n\n"
        "## 02_evaluation_comparison\nDots show all episode returns and lengths; small horizontal "
        "offsets separate ties. Black diamonds indicate mean return. Success means at least "
        "one kill. Length is a diagnostic, not an independent performance objective; the "
        "length axis shows the observed range. See evaluation_summary.csv for computed means, "
        "episode sample SDs, and success rates. No across-training-seed error bars are estimated.\n\n"
        f"## 03_paired_episode_results\nEpisode returns and paired history-minus-single differences "
        f"on shared evaluation seeds. {audit['identical_episode_pairs']}/{count} pairs match in all "
        "compared outcome fields. The CSVs contain no action traces or model weights; matching "
        "outcomes do not prove identical policies or explain the cause of a tie.\n\n"
        "## 04_training_episode_length\nMean episode length for completed episodes in each "
        "logged decision, restricted to the common budget. Shorter episodes can mean faster success "
        "or faster failure; interpret alongside reward and success.\n\n"
        "These figures describe preliminary results. They do not establish convergence, "
        "a statistically reliable history advantage, or completion of H2/H3 controls.\n"
    )
    (output / "figure_captions.md").write_text(captions, encoding="utf-8")
    print(f"Report figures written to {output}")
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Milestone output folder or four-CSV ZIP")
    parser.add_argument("--single-training", help="Original single-frame run folder or training CSV")
    parser.add_argument("--history-training", help="Optional history run folder or training CSV")
    parser.add_argument("--output", required=True, help="New figure directory")
    parser.add_argument("--window", type=int, default=20, help="Trailing training episode window")
    args = parser.parse_args()
    plot_report(args.input, args.output, args.single_training, args.history_training, args.window)


if __name__ == "__main__":
    main()
