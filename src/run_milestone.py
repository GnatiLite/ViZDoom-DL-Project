"""Finish a small milestone comparison using an already-saved baseline checkpoint.

Reuse the single-frame weights as-is, train history from scratch to the same
budget/seed, evaluate 20 development episodes each, and regenerate results.
This does not resume interrupted training or consume the reserved final seeds.
"""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys

import torch

from .collect_random import now, sha256, write_json
from .env import EnvConfig
from .train import TrainConfig


def read_baseline(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    required = {"condition", "seed", "decisions", "env_config", "train_config", "model_state"}
    missing = required - checkpoint.keys()
    if missing:
        raise ValueError(f"Missing baseline checkpoint fields: {sorted(missing)}")
    if checkpoint["condition"] != "single":
        raise ValueError("The baseline must be a single-frame checkpoint")
    env_config = EnvConfig(**checkpoint["env_config"])
    config = TrainConfig(**checkpoint["train_config"])
    budget = checkpoint["decisions"]
    if type(budget) is not int or budget <= 0 or budget % config.rollout_length:
        raise ValueError("Baseline budget must be a positive whole number of rollouts")
    if env_config.scenario != "predict_position" or env_config.image_size != 84:
        raise ValueError("This milestone workflow expects Predict Position at 84×84")
    return checkpoint, config, env_config


def run_command(*args):
    command = [sys.executable, "-m", *map(str, args)]
    print("Running:", subprocess.list2cmdline(command), flush=True)
    subprocess.run(command, check=True)


def run_milestone(baseline, output, device="cuda"):
    baseline = Path(baseline).resolve()
    checkpoint, config, env_config = read_baseline(baseline)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    manifest = {
        "status": "running", "started_utc": now(), "baseline": str(baseline),
        "baseline_sha256": sha256(baseline), "budget": checkpoint["decisions"],
        "training_seed": checkpoint["seed"], "conditions": ["single", "history"],
        "eval_split": "dev", "episode_seeds": list(range(1000, 1020)),
        "device": device, "scope": "preliminary one-training-seed H1 comparison",
        "remaining": "Three-seed primary comparison; repeated/shuffled controls for H2/H3; final evaluation",
    }
    write_json(output / "manifest.json", manifest)
    try:
        # Train with the checkpoint's resolved environment, even if the shared
        # scenario config has since changed. Only its file path changes.
        env_path = output / "env_config.json"
        write_json(env_path, asdict(env_config))
        config.env_config = str(env_path)
        config_path = output / "train_config.json"
        write_json(config_path, asdict(config))
        history_run = output / "train_history"
        run_command("src.train", "--config", config_path, "--condition", "history",
                    "--seed", checkpoint["seed"], "--budget", checkpoint["decisions"],
                    "--device", device, "--output", history_run)
        history_path = history_run / "checkpoint_final.pt"
        history = torch.load(history_path, map_location="cpu", weights_only=False)
        history_config = dict(history["train_config"])
        baseline_config = dict(checkpoint["train_config"])
        history_config.pop("env_config", None)
        baseline_config.pop("env_config", None)
        if (history["decisions"] != checkpoint["decisions"]
                or history["seed"] != checkpoint["seed"]
                or history["condition"] != "history"
                or history["env_config"] != checkpoint["env_config"]
                or history_config != baseline_config):
            raise ValueError("History checkpoint does not match the baseline protocol")
        eval_paths = []
        for condition, path in (("single", baseline), ("history", history_path)):
            eval_path = output / f"eval_{condition}"
            run_command("src.evaluate", "--checkpoint", path, "--split", "dev",
                        "--episodes", 20, "--device", device, "--output", eval_path)
            eval_paths.append(eval_path)
        run_command("src.plot_results", "--evaluations", *eval_paths,
                    "--output", output / "figures")
        notes = (
            f"# Preliminary milestone results\n\n"
            f"Predict Position; {checkpoint['decisions']:,} training decisions per condition; "
            f"one training seed ({checkpoint['seed']}); 20 shared development episodes per model.\n\n"
            "The single-frame baseline was recovered from a periodic checkpoint of an "
            "interrupted run; history was trained fresh to the same budget. This is not "
            "a resumed training run. Preserve the original interrupted logs as provenance.\n\n"
            "Use figures/results_table.csv for model means, figures/seed_scores.csv for "
            "episode SD and success rates, and figures/paired_differences.csv for the H1 "
            "difference. Episode SD is not across-training-seed uncertainty.\n\n"
            "There is one evaluated checkpoint per condition, so the evaluation figure "
            "shows points, not a learning trend. Do not infer convergence or establish "
            "H1 from this one-seed comparison. H2/H3 controls, further training seeds, "
            "and reserved final evaluation remain future work.\n"
        )
        (output / "report_notes.md").write_text(notes, encoding="utf-8")
        manifest["status"] = "complete"
        print(f"Milestone comparison complete. Open {output / 'figures'}", flush=True)
    except BaseException as exc:
        manifest.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        manifest["finished_utc"] = now()
        write_json(output / "manifest.json", manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, help="Existing single-frame checkpoint_*.pt")
    parser.add_argument("--output", required=True, help="New milestone run directory")
    parser.add_argument("--device", default="cuda", help="cuda, cpu, or mps")
    args = parser.parse_args()
    run_milestone(args.baseline, args.output, args.device)


if __name__ == "__main__":
    main()
