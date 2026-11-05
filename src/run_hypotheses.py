"""Run matched H1/H2/H3 experiments, reusing existing trusted team checkpoints.

By default evaluate 20 development episodes for single/history/repeated/shuffled.
Only missing conditions are trained, from scratch at the baseline's saved budget,
seed and settings. Reserved final evaluation seeds and trainer resume are unused.
"""
import argparse
from dataclasses import asdict
from pathlib import Path

import torch

from .collect_random import now, sha256, write_json
from .run_milestone import read_baseline, run_command
from .wrappers import CONDITIONS


def check_checkpoint(path, baseline, condition):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    required = {"model_state", "train_config", "env_config", "condition", "seed",
                "decisions", "in_channels", "num_actions"}
    missing = required - checkpoint.keys()
    if missing:
        raise ValueError(f"Missing checkpoint fields for {condition}: {sorted(missing)}")
    config = dict(checkpoint["train_config"])
    expected = dict(baseline["train_config"])
    config.pop("env_config", None)
    expected.pop("env_config", None)
    if (checkpoint["condition"] != condition
            or checkpoint["seed"] != baseline["seed"]
            or checkpoint["decisions"] != baseline["decisions"]
            or checkpoint["env_config"] != baseline["env_config"]
            or checkpoint["num_actions"] != baseline["num_actions"]
            or checkpoint["in_channels"] != (1 if condition == "single" else 4)
            or config != expected):
        raise ValueError(f"Checkpoint protocol does not match baseline: {condition}")
    return checkpoint


def run_hypotheses(baseline, output, history=None, repeated=None, shuffled=None, device="cuda", episodes=20):
    if type(episodes) is not int or not 1 <= episodes <= 20:
        raise ValueError("Development evaluation supports 1–20 episodes")
    baseline = Path(baseline).resolve()
    checkpoint, config, env_config = read_baseline(baseline)
    paths = {"single": baseline}
    for condition, path in (("history", history), ("repeated", repeated), ("shuffled", shuffled)):
        if path is not None:
            paths[condition] = Path(path).resolve()
    # Validate all reused checkpoints before starting any training.
    for condition, path in paths.items():
        check_checkpoint(path, checkpoint, condition)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    manifest = {
        "status": "running", "started_utc": now(), "conditions": list(CONDITIONS),
        "budget": checkpoint["decisions"], "training_seed": checkpoint["seed"],
        "eval_split": "dev", "episode_seeds": list(range(1000, 1000 + episodes)),
        "device": device, "reused_checkpoints": {c: str(p) for c, p in paths.items()},
        "checkpoint_sha256": {c: sha256(p) for c, p in paths.items()},
        "new_training_conditions": [c for c in CONDITIONS if c not in paths],
        "completed_training_conditions": [], "completed_evaluation_conditions": [],
        "scope": "preliminary one-training-seed comparisons for H1, H2, H3",
    }
    write_json(output / "manifest.json", manifest)
    try:
        env_path = output / "env_config.json"
        write_json(env_path, asdict(env_config))
        config.env_config = str(env_path)
        config_path = output / "train_config.json"
        write_json(config_path, asdict(config))
        for condition in CONDITIONS:
            if condition in paths:
                continue
            run = output / f"train_{condition}"
            run_command("src.train", "--config", config_path, "--condition", condition,
                        "--seed", checkpoint["seed"], "--budget", checkpoint["decisions"],
                        "--device", device, "--output", run)
            path = run / "checkpoint_final.pt"
            check_checkpoint(path, checkpoint, condition)
            paths[condition] = path
            manifest["checkpoint_sha256"][condition] = sha256(path)
            manifest["completed_training_conditions"].append(condition)
            write_json(output / "manifest.json", manifest)
        eval_paths = []
        for condition in CONDITIONS:
            eval_path = output / f"eval_{condition}"
            run_command("src.evaluate", "--checkpoint", paths[condition], "--split", "dev",
                        "--episodes", episodes, "--device", device, "--output", eval_path)
            eval_paths.append(eval_path)
            manifest["completed_evaluation_conditions"].append(condition)
            write_json(output / "manifest.json", manifest)
        run_command("src.plot_results", "--evaluations", *eval_paths,
                    "--output", output / "figures")
        manifest["checkpoints"] = {c: str(paths[c]) for c in CONDITIONS}
        notes = (
            "# Preliminary three-hypothesis comparison\n\n"
            f"Predict Position; {checkpoint['decisions']:,} training decisions per model; "
            f"training seed {checkpoint['seed']}; {episodes} shared development episodes.\n\n"
            "H1: history minus single. H2: history minus repeated current frame. "
            "H3: history minus shuffled older frames (newest stays last). Controls "
            "are trained under their own observation construction, not swapped only at evaluation.\n\n"
            "See figures/hypothesis_differences.csv for seed-level effects and "
            "figures/hypothesis_summary.csv for their aggregation. Positive return "
            "differences favour the stated history hypothesis. A one-seed result is "
            "preliminary and cannot establish significance or convergence. No trained "
            "control results are assumed before these runs complete.\n\n"
            "All four models are evaluated again under the current common evaluator. "
            "Keep historical evaluations unchanged. Figures show checkpoint points, "
            "not evaluation learning curves. Further seeds, sufficient shared training "
            "budgets, action diagnostics, and reserved final evaluation remain later work.\n"
        )
        (output / "report_notes.md").write_text(notes, encoding="utf-8")
        manifest["status"] = "complete"
        print(f"H1/H2/H3 comparison complete. Open {output / 'figures'}", flush=True)
    except BaseException as exc:
        manifest.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        manifest["finished_utc"] = now()
        write_json(output / "manifest.json", manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, help="Existing single-frame checkpoint")
    parser.add_argument("--history", help="Reuse a matched history checkpoint instead of training it")
    parser.add_argument("--repeated", help="Optional matched repeated-frame checkpoint")
    parser.add_argument("--shuffled", help="Optional matched shuffled-history checkpoint")
    parser.add_argument("--output", required=True, help="New run directory; existing runs are preserved")
    parser.add_argument("--device", default="cuda", help="cuda, cpu, or mps")
    parser.add_argument("--episodes", type=int, default=20, help="Development episodes per condition")
    args = parser.parse_args()
    run_hypotheses(args.baseline, args.output, args.history, args.repeated,
                   args.shuffled, args.device, args.episodes)


if __name__ == "__main__":
    main()
