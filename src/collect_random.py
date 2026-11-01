"""Collect reproducible B0 episodes, small debug samples, and provenance."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np
from PIL import Image, ImageDraw

from .env import load_config, make_env
from .wrappers import CONDITIONS


def now():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def command_output(args):
    result = subprocess.run(args, capture_output=True, text=True, check=False)
    return result.stdout.strip() if result.returncode == 0 else None


def save_panel(observation, path, condition):
    c, h, w = observation.shape
    panel = Image.new("RGB", (c * w, h + 25), "white")
    draw = ImageDraw.Draw(panel)
    for channel, frame in enumerate(observation):
        panel.paste(Image.fromarray(frame).convert("RGB"), (channel * w, 25))
        draw.text((channel * w + 2, 5), f"channel {channel}", fill="black")
    panel.save(path)


def collect(config_path, output, episodes=20, condition="history", policy_seed=4000,
            shuffle_seed=3000, sample_steps=32):
    if not 1 <= episodes <= 20:
        raise ValueError("Development collection supports 1–20 episodes (seeds 1000–1019)")
    if policy_seed < 0 or shuffle_seed < 0 or sample_steps < 0:
        raise ValueError("Seeds and sample_steps must be nonnegative")
    config = load_config(config_path)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)  # Never silently replace a run.
    manifest = {
        "run_id": output.name, "status": "running", "started_utc": now(),
        "command": sys.argv, "policy": "uniform_random", "condition": condition,
        "training_seed": None, "checkpoint_decisions": None, "eval_split": "dev",
        "episode_seeds": list(range(1000, 1000 + episodes)),
        "policy_rng_seeds": list(range(policy_seed, policy_seed + episodes)),
        "shuffle_seed": shuffle_seed, "sample_steps": sample_steps,
        "python": sys.version, "platform": platform.platform(),
        "cpu_count": os.cpu_count(), "processor": platform.processor(),
        "packages": {p: version(p) for p in ("vizdoom", "gymnasium", "numpy", "Pillow")},
        "git_revision": command_output(["git", "rev-parse", "HEAD"]),
        "git_status": command_output(["git", "status", "--porcelain"]),
        "source_sha256": {p.name: sha256(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
    }
    for name in ("meminfo", "cpuinfo"):
        path = Path("/proc") / name
        if path.exists():
            # Hardware metadata only; avoid collecting unrelated environment variables.
            prefixes = ("MemTotal:",) if name == "meminfo" else ("model name",)
            manifest[name] = next((s for s in path.read_text().splitlines() if s.startswith(prefixes)), None)
    write_json(output / "manifest.json", manifest)
    env = None
    rows = []
    samples = {k: [] for k in ("observations", "next_observations", "actions", "rewards",
                              "terminated", "truncated", "ticks", "final_observation_valid")}
    frames = []
    started = time.perf_counter()
    try:
        env = make_env(config, condition, shuffle_seed, render_mode="rgb_array")
        base = env.unwrapped
        manifest["environment"] = base.description()
        manifest["scenario_sha256"] = {
            ext: sha256(base.cfg_path.with_suffix(ext)) for ext in (".cfg", ".wad")}
        write_json(output / "manifest.json", manifest)
        fields = ["run_id", "condition", "training_seed", "checkpoint_decisions", "eval_split",
                  "eval_episode_seed", "policy_rng_seed", "episode_return", "episode_decisions",
                  "episode_ticks", "terminated", "truncated", "wall_seconds", "kills",
                  "health", "success", "end_reason"]
        with (output / "episodes.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for index in range(episodes):
                episode_seed = 1000 + index
                rng = np.random.default_rng(policy_seed + index)
                obs, _ = env.reset(seed=episode_seed)
                episode_started = time.perf_counter()
                total = 0.0
                if index == 0:
                    frames.append(Image.fromarray(env.render()))
                while True:
                    action = int(rng.integers(env.action_space.n))
                    next_obs, reward, terminated, truncated, info = env.step(action)
                    total += reward
                    if not np.isclose(total, info["engine_total_reward"], atol=1e-5):
                        raise AssertionError("Accumulated rewards differ from ViZDoom total")
                    if index == 0 and len(samples["actions"]) < sample_steps:
                        values = (obs, next_obs, action, reward, terminated, truncated,
                                  info["ticks"], info["final_observation_valid"])
                        for key, value in zip(samples, values):
                            samples[key].append(value)
                        if info["final_observation_valid"]:
                            frames.append(Image.fromarray(env.render()))
                            save_panel(next_obs, output / "observation_channels.png", condition)
                    obs = next_obs
                    if terminated or truncated:
                        break
                row = {
                    "run_id": output.name, "condition": condition,
                    "training_seed": "", "checkpoint_decisions": "", "eval_split": "dev",
                    "eval_episode_seed": episode_seed, "policy_rng_seed": policy_seed + index,
                    "episode_return": total, "episode_decisions": info["episode_decisions"],
                    "episode_ticks": info["episode_ticks"], "terminated": terminated,
                    "truncated": truncated, "wall_seconds": time.perf_counter() - episode_started,
                    "kills": info["kills"], "health": info["health"],
                    "success": int(info["kills"] > 0) if config.scenario in ("basic", "predict_position") else "",
                    "end_reason": info["end_reason"],
                }
                rows.append(row)
                writer.writerow(row)
                handle.flush()
        duration = time.perf_counter() - started
        returns = np.array([row["episode_return"] for row in rows])
        summary = {
            "episodes": episodes, "mean_return": float(returns.mean()),
            "episode_return_sample_sd": float(returns.std(ddof=1)) if episodes > 1 else None,
            "min_return": float(returns.min()), "max_return": float(returns.max()),
            "mean_episode_ticks": float(np.mean([r["episode_ticks"] for r in rows])),
            "success_rate": float(np.mean([r["success"] for r in rows])) if config.scenario != "take_cover" else None,
            "terminated_episodes": sum(r["terminated"] for r in rows),
            "truncated_episodes": sum(r["truncated"] for r in rows),
            "collection_wall_seconds": duration,
            "collection_decisions_per_second": sum(r["episode_decisions"] for r in rows) / duration,
            "variability_unit": "evaluation episodes, NOT training seeds",
            "throughput_scope": "random collection including resets and debug output; NOT PPO training",
        }
        write_json(output / "summary.json", summary)
        if samples["actions"]:
            np.savez_compressed(output / "sample_transitions.npz",
                                **{k: np.asarray(v) for k, v in samples.items()})
        if len(frames) > 1:
            frames[0].save(output / "preview.gif", save_all=True, append_images=frames[1:],
                           duration=round(1000 * config.action_repeat / 35), loop=0)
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
    parser.add_argument("--config", default="configs/basic.json")
    parser.add_argument("--output", required=True, help="New run directory (must not exist)")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--condition", choices=CONDITIONS, default="history")
    parser.add_argument("--policy-seed", type=int, default=4000)
    parser.add_argument("--shuffle-seed", type=int, default=3000)
    parser.add_argument("--sample-steps", type=int, default=32)
    args = parser.parse_args()
    collect(args.config, args.output, args.episodes, args.condition,
            args.policy_seed, args.shuffle_seed, args.sample_steps)


if __name__ == "__main__":
    main()
