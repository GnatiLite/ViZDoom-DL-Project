"""Evaluate a saved PPO policy with fixed development or final episode seeds.

The checkpoint supplies the model, condition, and resolved environment config.
Pixels stay uint8; ActorCritic normalises them once at the model boundary.
Development scores may guide pilots. Final scores use reserved seeds and should
only be collected after the team freezes the experiment protocol.
"""
import argparse
import csv
from dataclasses import asdict
from importlib.metadata import version
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
import torch

from .checkpoints import load_checkpoint
from .collect_random import command_output, now, sha256, write_json
from .env import EnvConfig, make_env
from .model import ActorCritic
from .wrappers import CONDITIONS


EPISODE_FIELDS = [
    "run_id", "condition", "training_seed", "checkpoint_decisions", "eval_split",
    "eval_episode_seed", "policy_rng_seed", "episode_return", "episode_decisions",
    "episode_ticks", "terminated", "truncated", "wall_seconds", "kills",
    "health", "success", "end_reason",
]
SPLITS = {"dev": (1000, 20), "final": (2000, 50)}


def summarize(rows):
    """Summarise episodes for one checkpoint; SD is not across training seeds."""
    if not rows:
        raise ValueError("Cannot summarise an empty evaluation")
    returns = np.array([r["episode_return"] for r in rows], dtype=float)
    if not np.isfinite(returns).all():
        raise ValueError("Episode returns must be finite")
    success = [r["success"] for r in rows if r["success"] != ""]
    return {
        "episodes": len(rows), "mean_return": float(returns.mean()),
        "episode_return_sample_sd": float(returns.std(ddof=1)) if len(rows) > 1 else None,
        "min_return": float(returns.min()), "max_return": float(returns.max()),
        "mean_episode_decisions": float(np.mean([r["episode_decisions"] for r in rows])),
        "mean_episode_ticks": float(np.mean([r["episode_ticks"] for r in rows])),
        "success_rate": float(np.mean(success)) if success else None,
        "terminated_episodes": sum(bool(r["terminated"]) for r in rows),
        "truncated_episodes": sum(bool(r["truncated"]) for r in rows),
        "variability_unit": "evaluation episodes, NOT training seeds",
    }


def evaluate(checkpoint, output, split="dev", episodes=None, device="cpu"):
    if split not in SPLITS:
        raise ValueError(f"split must be one of {list(SPLITS)}")
    first_seed, limit = SPLITS[split]
    episodes = limit if episodes is None else episodes
    if type(episodes) is not int or not 1 <= episodes <= limit:
        raise ValueError(f"{split} evaluation supports 1–{limit} episodes")
    checkpoint = Path(checkpoint)
    # Use checkpoints produced by the team's trainer; torch.load uses pickle.
    ckpt = load_checkpoint(checkpoint)
    required = {"model_state", "in_channels", "num_actions", "condition", "seed",
                "decisions", "env_config", "train_config"}
    missing = required - ckpt.keys()
    if missing:
        raise ValueError(f"Missing checkpoint fields: {sorted(missing)}")
    if ckpt["condition"] not in CONDITIONS:
        raise ValueError("Unknown checkpoint observation condition")
    config = EnvConfig(**ckpt["env_config"])
    if config.image_size != 84:
        raise ValueError("ActorCritic requires 84×84 observations")
    channels = 1 if ckpt["condition"] == "single" else 4
    if ckpt["in_channels"] != channels:
        raise ValueError("Checkpoint channels do not match its condition")
    device = torch.device(device)
    model = ActorCritic(ckpt["in_channels"], ckpt["num_actions"]).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    manifest = {
        "run_id": output.name, "status": "running", "started_utc": now(),
        "command": sys.argv, "policy": "ppo", "action_selection": "argmax",
        "condition": ckpt["condition"], "training_seed": ckpt["seed"],
        "checkpoint_decisions": ckpt["decisions"], "checkpoint": str(checkpoint.resolve()),
        "checkpoint_sha256": sha256(checkpoint), "training_git_revision": ckpt.get("git_revision"),
        "train_config": ckpt["train_config"], "env_config": asdict(config),
        "eval_split": split, "episode_seeds": list(range(first_seed, first_seed + episodes)),
        "shuffle_seed": 3000, "device": str(device), "python": sys.version,
        "platform": platform.platform(), "git_revision": command_output(["git", "rev-parse", "HEAD"]),
        "git_status": command_output(["git", "status", "--porcelain"]),
        "packages": {p: version(p) for p in ("torch", "vizdoom", "gymnasium", "numpy", "Pillow")},
        "source_sha256": {name: sha256(Path(__file__).with_name(name))
                          for name in ("evaluate.py", "model.py", "env.py", "wrappers.py")},
    }
    write_json(output / "manifest.json", manifest)
    env = None
    rows = []
    started = time.perf_counter()
    try:
        env = make_env(config, condition=ckpt["condition"], shuffle_seed=3000)
        if env.observation_space.shape != (channels, 84, 84):
            raise ValueError("Environment observation shape does not match checkpoint")
        if env.action_space.n != ckpt["num_actions"]:
            raise ValueError("Environment action count does not match checkpoint")
        base = env.unwrapped
        description = base.description()
        # Newer checkpoints can store the full mapping; older trainer checkpoints
        # require reviewing the recorded training/evaluation source revisions.
        saved_env = ckpt.get("environment")
        if saved_env and any(saved_env[key] != description[key]
                             for key in ("action_vectors", "action_labels")):
            raise ValueError("Environment action mapping differs from checkpoint")
        manifest["environment"] = description
        manifest["scenario_sha256"] = {
            ext: sha256(base.cfg_path.with_suffix(ext)) for ext in (".cfg", ".wad")}
        manifest["training_action_mapping_verified"] = bool(saved_env)
        write_json(output / "manifest.json", manifest)
        with (output / "episodes.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=EPISODE_FIELDS)
            writer.writeheader()
            for seed in manifest["episode_seeds"]:
                obs, _ = env.reset(seed=seed)
                episode_started = time.perf_counter()
                total = 0.0
                while True:
                    obs_t = torch.as_tensor(obs, dtype=torch.uint8, device=device).unsqueeze(0)
                    with torch.inference_mode():
                        dist, _ = model(obs_t)
                        if not torch.isfinite(dist.probs).all():
                            raise ValueError("Non-finite policy probabilities")
                        action = int(dist.probs.argmax(dim=-1).item())
                    obs, reward, terminated, truncated, info = env.step(action)
                    total += reward
                    if not np.isfinite(total) or not np.isclose(
                            total, info["engine_total_reward"], rtol=1e-7, atol=1e-5):
                        raise AssertionError("Accumulated rewards differ from ViZDoom total")
                    if terminated or truncated:
                        break
                row = {
                    "run_id": output.name, "condition": ckpt["condition"],
                    "training_seed": ckpt["seed"], "checkpoint_decisions": ckpt["decisions"],
                    "eval_split": split, "eval_episode_seed": seed, "policy_rng_seed": "",
                    "episode_return": total, "episode_decisions": info["episode_decisions"],
                    "episode_ticks": info["episode_ticks"], "terminated": terminated,
                    "truncated": truncated, "wall_seconds": time.perf_counter() - episode_started,
                    "kills": info["kills"], "health": info["health"],
                    "success": int(info["kills"] > 0) if config.scenario != "take_cover" else "",
                    "end_reason": info["end_reason"],
                }
                rows.append(row)
                writer.writerow(row)
                handle.flush()
        summary = summarize(rows)
        summary["evaluation_wall_seconds"] = time.perf_counter() - started
        write_json(output / "summary.json", summary)
        manifest["status"] = "complete"
        print(json.dumps(summary, indent=2))
        return summary
    except BaseException as exc:
        manifest.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        if env is not None:
            env.close()
        manifest.update(finished_utc=now(), completed_episodes=len(rows))
        write_json(output / "manifest.json", manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="Team trainer checkpoint_*.pt")
    parser.add_argument("--output", required=True, help="New evaluation directory")
    parser.add_argument("--split", choices=SPLITS, default="dev")
    parser.add_argument("--episodes", type=int, help="Default: 20 dev or 50 final")
    parser.add_argument("--device", default="cpu", help="cpu, cuda, or mps")
    args = parser.parse_args()
    evaluate(args.checkpoint, args.output, args.split, args.episodes, args.device)


if __name__ == "__main__":
    main()
