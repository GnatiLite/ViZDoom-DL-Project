"""PPO training for ViZDoom visual-history study.

Library choice
--------------
Implemented from scratch in PyTorch rather than via Stable-Baselines3.  This
matches the exact CNN architecture and loss formula in plan.md §4, lets us
control every detail of the GAE/truncation semantics required by the custom
environment, and is appropriate for a Deep Learning course implementation.
SB3 compatibility was noted as unverified in docs/protocol.md; a scratch implementation
avoids that integration risk.

Environment steps (decisions)
------------------------------
One call to env.step() = one agent-environment transition = one decision.
Decisions are not Doom simulator ticks (one decision covers up to action_repeat
ticks) and are not optimizer gradient steps.  The budget flag counts decisions.
With a single environment, total decisions = rollouts × rollout_length, rounded
up to the nearest rollout boundary; the final tally may exceed --budget by at
most rollout_length - 1.

Observation normalisation
--------------------------
The environment returns uint8 observations in [0, 255].  Division by 255 happens
exactly once, inside ActorCritic.forward() and ActorCritic.get_value().  Do NOT
divide before calling those methods.

Resuming
---------
Resume restores model/optimiser state, saved environment/PPO configs and cumulative
decision, episode and update counts. It is not an exact trajectory continuation.
The environment and its internal RNGs are recreated from scratch; the shuffle RNG
stream will differ from a continuous run after the resume point.  Log files are
opened in append mode so existing rows are preserved.

Checkpoint / log schema for Rahul (evaluation owner)
------------------------------------------------------
Each run directory contains:

  checkpoint_XXXXXXXX.pt   periodic checkpoints (every checkpoint_interval decisions)
  checkpoint_final.pt      always written at the end of the run
  training_episodes.csv    one row per completed training episode
  training_updates.csv     one row per PPO update (averaged over all minibatches)
  manifest.json            provenance, config, status, package versions
  summary.json             final decision/episode/throughput totals

checkpoint_*.pt keys
  decisions       int    cumulative decisions when saved
  episodes        int    cumulative completed episodes when saved
  model_state     dict   model.state_dict()
  optimizer_state dict   optimizer.state_dict()
  in_channels     int    1 (single) or 4 (history/repeated/shuffled)
  num_actions     int    env.action_space.n
  updates         int    cumulative PPO updates
  elapsed_seconds float  measured training time carried across new checkpoints
  environment     dict   action labels/vectors and environment description
  schema_version  int    2 (legacy checkpoints omit these additional fields)
  condition       str    observation condition used during training
  seed            int    training seed
  train_config    dict   full TrainConfig as dict
  env_config      dict   full EnvConfig as dict
  git_revision    str    HEAD commit hash
  packages        dict   torch/vizdoom/gymnasium/numpy versions
  saved_utc       str    ISO-8601 UTC timestamp

Loading example (for Rahul):
    import torch
    from src.checkpoints import load_checkpoint
    from src.model import ActorCritic
    from src.env import EnvConfig, make_env

    ckpt = load_checkpoint("results/.../checkpoint_final.pt")
    model = ActorCritic(ckpt["in_channels"], ckpt["num_actions"])
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    env_cfg  = EnvConfig(**ckpt["env_config"])
    env      = make_env(env_cfg, condition=ckpt["condition"])
    obs, _   = env.reset(seed=EVAL_SEED)
    obs_t    = torch.tensor(obs, dtype=torch.uint8).unsqueeze(0)
    dist, _  = model(obs_t)
    action   = dist.probs.argmax(dim=-1).item()   # deterministic evaluation

training_episodes.csv fields
  decisions           cumulative decisions when this episode ended (x-axis for curves)
  episode             cumulative episode index (1-based)
  episode_return      undiscounted sum of raw rewards; labelled as training metric
  episode_decisions   number of env.step() calls in this episode
  episode_ticks       actual ViZDoom ticks in this episode
  end_reason          "terminal" (death/goal) or "time_limit" (external cap)
  kills               diagnostic only; never a policy input
  health              diagnostic only; never a policy input
  elapsed_seconds     wall time at rollout collection completion; see docs/protocol.md

training_updates.csv fields
  decisions           cumulative decisions when update finished
  update              cumulative update index (1-based)
  policy_loss         mean clipped surrogate loss (positive = bad)
  value_loss          mean MSE value loss
  entropy             mean policy entropy
  approx_kl           approximate reverse KL: E[(r-1) - log(r)]
  clip_fraction       fraction of ratios outside [1-ε, 1+ε]
  total_loss          policy_loss + value_coef*value_loss - entropy_coef*entropy
"""

import argparse
import csv
import json
import math
import os
import platform
import random
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, fields
from datetime import datetime, timezone
from importlib.metadata import version as pkg_version
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .checkpoints import load_checkpoint
from .env import EnvConfig, load_config, make_env
from .model import ActorCritic
from .wrappers import CONDITIONS


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class TrainConfig:
    env_config: str = "configs/basic.json"
    rollout_length: int = 256
    ppo_epochs: int = 4
    minibatch_size: int = 64
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_epsilon: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    max_grad_norm: float = 0.5
    normalize_advantages: bool = True
    checkpoint_interval: int = 50000
    reward_scale: float = 1.0

    def __post_init__(self):
        for name in ("rollout_length", "minibatch_size", "ppo_epochs", "checkpoint_interval"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.rollout_length % self.minibatch_size:
            raise ValueError("rollout_length must be divisible by minibatch_size")
        for name in ("learning_rate", "gamma", "gae_lambda", "clip_epsilon",
                     "value_coef", "entropy_coef", "max_grad_norm", "reward_scale"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number")
            if value < 0 or (name not in ("value_coef", "entropy_coef") and value == 0):
                raise ValueError(f"Invalid {name}: {value}")
        if self.gamma > 1 or self.gae_lambda > 1 or self.clip_epsilon >= 1:
            raise ValueError("gamma/lambda must be <= 1 and clip_epsilon < 1")
        if type(self.normalize_advantages) is not bool:
            raise ValueError("normalize_advantages must be boolean")


def load_train_config(path: str) -> TrainConfig:
    data = json.loads(Path(path).read_text())
    unknown = set(data) - {f.name for f in fields(TrainConfig)}
    if unknown:
        raise ValueError(f"Unknown training config keys: {sorted(unknown)}")
    return TrainConfig(**data)


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def _now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _get_device(override: str | None = None) -> torch.device:
    if override:
        return torch.device(override)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _command_output(args: list) -> str | None:
    result = subprocess.run(args, capture_output=True, text=True, check=False)
    return result.stdout.strip() if result.returncode == 0 else None


def _pkg(name: str) -> str:
    try:
        return pkg_version(name)
    except Exception:
        return "unknown"


# ---------------------------------------------------------------------------
# Rollout collection
# ---------------------------------------------------------------------------

def _collect_rollout(
    env, model: ActorCritic, current_obs: np.ndarray,
    device: torch.device, rollout_length: int, reward_scale: float = 1.0
) -> tuple[dict, np.ndarray, list]:
    """Collect rollout_length transitions with the current policy.

    Parameters
    ----------
    env          : wrapped Gymnasium environment (VisualHistory over DoomEnv)
    model        : ActorCritic; called with no_grad in eval mode
    current_obs  : uint8 ndarray (C, H, W), observation to start from
    device       : torch device
    rollout_length : number of env.step() calls

    Returns
    -------
    rollout : dict of numpy arrays, each shape (rollout_length, ...)
        obs, next_obs : uint8 (T, C, H, W)
        actions       : int64 (T,)
        rewards       : float32 (T,)
        terminated    : bool (T,)  — natural episode end
        truncated     : bool (T,)  — external tick-cap end
        log_probs     : float32 (T,)  — log π(a|s) under old policy
        values        : float32 (T,)  — V(s) under old policy
    next_obs      : uint8 ndarray (C, H, W) to start the next rollout
    completed     : list of info dicts for each episode that finished
    """
    T = rollout_length
    shape = current_obs.shape
    obs_buf       = np.zeros((T, *shape), dtype=np.uint8)
    next_obs_buf  = np.zeros((T, *shape), dtype=np.uint8)
    action_buf    = np.zeros(T, dtype=np.int64)
    reward_buf    = np.zeros(T, dtype=np.float32)
    terminated_buf = np.zeros(T, dtype=np.bool_)
    truncated_buf  = np.zeros(T, dtype=np.bool_)
    log_prob_buf  = np.zeros(T, dtype=np.float32)
    value_buf     = np.zeros(T, dtype=np.float32)

    completed = []
    model.eval()
    obs = current_obs

    for t in range(T):
        obs_buf[t] = obs
        obs_t = torch.tensor(obs, dtype=torch.uint8, device=device).unsqueeze(0)

        with torch.no_grad():
            dist, value = model(obs_t)
            action    = dist.sample()
            log_prob  = dist.log_prob(action)

        action_i = int(action.item())
        next_obs, reward, terminated, truncated, info = env.step(action_i)

        next_obs_buf[t]   = next_obs
        action_buf[t]     = action_i
        reward_buf[t]     = float(reward) * reward_scale
        terminated_buf[t] = bool(terminated)
        truncated_buf[t]  = bool(truncated)
        log_prob_buf[t]   = float(log_prob.item())
        value_buf[t]      = float(value.item())

        if terminated or truncated:
            completed.append({
                "decision_offset":   t + 1,
                "episode_return":    info["episode_return"],
                "episode_decisions": info["episode_decisions"],
                "episode_ticks":     info["episode_ticks"],
                "end_reason":        info["end_reason"],
                "kills":             info.get("kills", 0),
                "health":            info.get("health", 0.0),
            })
            next_obs, _ = env.reset()

        obs = next_obs

    rollout = {
        "obs":        obs_buf,
        "next_obs":   next_obs_buf,
        "actions":    action_buf,
        "rewards":    reward_buf,
        "terminated": terminated_buf,
        "truncated":  truncated_buf,
        "log_probs":  log_prob_buf,
        "values":     value_buf,
    }
    return rollout, obs, completed


# ---------------------------------------------------------------------------
# GAE advantage estimation
# ---------------------------------------------------------------------------

def _compute_gae(
    rollout: dict, model: ActorCritic, device: torch.device,
    gamma: float, gae_lambda: float
) -> tuple[np.ndarray, np.ndarray]:
    """Compute GAE advantages and return targets.

    From docs/protocol.md, the correct semantics for this environment are:

        TD residual:
            delta_t = r_t + γ · (1 − terminated_t) · V(next_s_t) − V(s_t)

        GAE recursion multiplier:
            γ · λ · (1 − (terminated_t OR truncated_t))

    The bootstrap value V(next_s_t) is:
      • 0               when terminated_t  (natural episode end, no future reward)
      • V(next_obs_t)   when truncated_t   (time-limit end; next_obs holds the
                                            real final image before the reset)
      • values[t+1]     for mid-rollout ongoing steps  (already computed)
      • V(next_obs_t)   for the last rollout step when the episode is still ongoing

    The model is called in a single batch for all steps that need a bootstrap
    value so that only one forward pass is required regardless of how many
    truncations occur within the rollout.

    Returns
    -------
    advantages : float32 (T,)
    returns    : float32 (T,)   (advantages + values, used as regression targets)
    """
    T          = len(rollout["rewards"])
    rewards    = rollout["rewards"]
    terminated = rollout["terminated"]
    truncated  = rollout["truncated"]
    values     = rollout["values"]
    next_obs   = rollout["next_obs"]

    # Identify steps that need a model call for bootstrapping.
    last_step_ongoing = not bool(terminated[T - 1] or truncated[T - 1])
    bootstrap_idx = [
        t for t in range(T)
        if truncated[t] or (t == T - 1 and last_step_ongoing)
    ]

    # Fill next_values for steps that don't need a bootstrap call.
    next_values = np.zeros(T, dtype=np.float32)
    for t in range(T):
        if terminated[t]:
            next_values[t] = 0.0                   # no future reward after death/goal
        elif not truncated[t] and t < T - 1:
            next_values[t] = values[t + 1]         # next step already in buffer

    # Batch-compute bootstrap values (truncated steps + rollout boundary).
    if bootstrap_idx:
        batch_obs = np.stack([next_obs[t] for t in bootstrap_idx])
        batch_t   = torch.tensor(batch_obs, dtype=torch.uint8, device=device)
        with torch.no_grad():
            boot_vals = model.get_value(batch_t).cpu().numpy()
        for i, t in enumerate(bootstrap_idx):
            next_values[t] = float(boot_vals[i])

    # Backward GAE pass.
    advantages = np.zeros(T, dtype=np.float32)
    last_gae   = 0.0
    for t in reversed(range(T)):
        # Stop advantage propagation across episode boundaries.
        cont_mask = 1.0 - float(terminated[t] or truncated[t])
        # Bootstrap from value of next state only when episode has not ended naturally.
        delta = (rewards[t]
                 + gamma * (1.0 - float(terminated[t])) * next_values[t]
                 - values[t])
        last_gae      = delta + gamma * gae_lambda * cont_mask * last_gae
        advantages[t] = last_gae

    returns = advantages + values
    return advantages, returns


# ---------------------------------------------------------------------------
# PPO update
# ---------------------------------------------------------------------------

def _ppo_update(
    rollout: dict, advantages: np.ndarray, returns: np.ndarray,
    model: ActorCritic, optimizer: torch.optim.Optimizer,
    cfg: TrainConfig, device: torch.device
) -> dict:
    """Run cfg.ppo_epochs passes over the rollout with random minibatches.

    Loss (from plan.md §4):
        total = policy_loss + value_coef * value_loss − entropy_coef * entropy
        policy_loss = −E[min(r·A, clip(r, 1−ε, 1+ε)·A)]
        value_loss  = MSE(V(s), returns)
        entropy     = H(π(·|s))

    Returns averaged statistics across all minibatches and epochs.
    """
    T = len(rollout["rewards"])

    obs_t     = torch.tensor(rollout["obs"],      dtype=torch.uint8,   device=device)
    actions_t = torch.tensor(rollout["actions"],  dtype=torch.long,    device=device)
    old_lp_t  = torch.tensor(rollout["log_probs"],dtype=torch.float32, device=device)
    adv_t     = torch.tensor(advantages,          dtype=torch.float32, device=device)
    ret_t     = torch.tensor(returns,             dtype=torch.float32, device=device)

    if cfg.normalize_advantages:
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std(unbiased=adv_t.numel() > 1) + 1e-8)

    stats_list = []
    indices    = np.arange(T)

    model.train()
    for _ in range(cfg.ppo_epochs):
        np.random.shuffle(indices)
        for start in range(0, T, cfg.minibatch_size):
            mb = torch.as_tensor(
                indices[start : start + cfg.minibatch_size],
                dtype=torch.long, device=device,
            )
            dist, values = model(obs_t[mb])
            log_probs    = dist.log_prob(actions_t[mb])
            entropy      = dist.entropy().mean()

            logratio     = log_probs - old_lp_t[mb]
            ratio        = logratio.exp()
            mb_adv       = adv_t[mb]

            policy_loss = -torch.min(
                ratio * mb_adv,
                torch.clamp(ratio, 1.0 - cfg.clip_epsilon, 1.0 + cfg.clip_epsilon) * mb_adv,
            ).mean()

            value_loss = ((values - ret_t[mb]) ** 2).mean()
            total_loss = (policy_loss
                          + cfg.value_coef   * value_loss
                          - cfg.entropy_coef * entropy)

            if not torch.isfinite(total_loss):
                raise FloatingPointError("Non-finite PPO loss")
            optimizer.zero_grad()
            total_loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm, error_if_nonfinite=True)
            optimizer.step()

            with torch.no_grad():
                # Approximate reverse KL: E[(r − 1) − log r]; always ≥ 0.
                approx_kl     = ((ratio - 1) - logratio).mean().item()
                clip_fraction = (torch.abs(ratio - 1) > cfg.clip_epsilon).float().mean().item()

            stats_list.append({
                "policy_loss":   policy_loss.item(),
                "value_loss":    value_loss.item(),
                "entropy":       entropy.item(),
                "approx_kl":     approx_kl,
                "clip_fraction": clip_fraction,
                "total_loss":    total_loss.item(),
            })

    # Average across all (epoch × minibatch) updates.
    return {k: float(np.mean([s[k] for s in stats_list])) for k in stats_list[0]}


# ---------------------------------------------------------------------------
# Checkpoint I/O
# ---------------------------------------------------------------------------

def _save_checkpoint(
    path: Path, model: ActorCritic, optimizer: torch.optim.Optimizer,
    decisions: int, episodes: int,
    cfg: TrainConfig, env_cfg: EnvConfig,
    condition: str, seed: int, train_cfg_path: str,
    updates: int, elapsed_seconds: float, environment: dict,
) -> None:
    torch.save(
        {
            "schema_version":  2,
            "updates":         updates,
            "elapsed_seconds": elapsed_seconds,
            "environment":     environment,
            "decisions":       decisions,
            "episodes":        episodes,
            "model_state":     model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "in_channels":     model.in_channels,
            "num_actions":     int(model.num_actions),
            "condition":       condition,
            "seed":            seed,
            "train_config":    asdict(cfg),
            "env_config":      asdict(env_cfg),
            "train_cfg_path":  str(train_cfg_path),
            "git_revision":    _command_output(["git", "rev-parse", "HEAD"]),
            "packages":        {p: _pkg(p) for p in ("torch", "vizdoom", "gymnasium", "numpy")},
            "saved_utc":       _now_utc(),
        },
        path,
    )


def _validate_resume_logs(output, ckpt):
    """Never append a recovered checkpoint behind (or ahead of) existing logs."""
    for filename, field, expected in (
        ("training_updates.csv", "decisions", ckpt["decisions"]),
        ("training_episodes.csv", "episode", ckpt["episodes"]),
    ):
        path = output / filename
        if not path.exists():
            raise ValueError("Resume logs missing; use --output with a new directory")
        with path.open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        actual = int(rows[-1][field]) if rows else 0
        if actual != expected or any(int(r.get("decisions", 0)) > ckpt["decisions"] for r in rows):
            raise ValueError("Resume checkpoint and logs differ; use --output with a new directory")


# ---------------------------------------------------------------------------
# Main training function
# ---------------------------------------------------------------------------

def train(
    cfg: TrainConfig,
    condition: str,
    seed: int,
    budget: int,
    output: Path,
    train_cfg_path: str,
    device_override: str | None = None,
    resume_path: str | None = None,
) -> None:
    """Train a PPO agent and write all artefacts to output/.

    Parameters
    ----------
    cfg            : resolved TrainConfig
    condition      : observation condition ("single", "history", "repeated", "shuffled")
    seed           : training seed for Python / NumPy / PyTorch / first env reset
    budget         : target number of agent-environment decisions
    output         : new directory, or matching checkpoint directory for resume
    train_cfg_path : path to the config JSON (recorded in manifest)
    device_override: force a specific device string; None = auto-detect
    resume_path    : path to a checkpoint to resume from; None = fresh run
    """
    if type(budget) is not int or budget <= 0:
        raise ValueError("budget must be a positive integer")
    output = Path(output)
    ckpt = load_checkpoint(resume_path) if resume_path else None
    if ckpt:
        cfg = TrainConfig(**ckpt["train_config"])
        condition, seed = ckpt["condition"], ckpt["seed"]
        env_cfg = EnvConfig(**ckpt["env_config"])
        train_cfg_path = ckpt.get("train_cfg_path", train_cfg_path)
        if budget <= ckpt["decisions"]:
            raise ValueError("budget must exceed the checkpoint's cumulative decisions")
    else:
        env_cfg = load_config(cfg.env_config)
    if env_cfg.image_size != 84:
        raise ValueError("ActorCritic requires 84×84 observations")
    append = bool(ckpt and output.exists())
    previous_manifest = None
    if append:
        if output.resolve() != Path(resume_path).resolve().parent:
            raise ValueError("Use a new output directory or the checkpoint's own directory")
        _validate_resume_logs(output, ckpt)
        previous_manifest = json.loads((output / "manifest.json").read_text())
    else:
        output.mkdir(parents=True, exist_ok=False)

    _seed_everything(seed)
    device = _get_device(device_override)
    env = make_env(env_cfg, condition, shuffle_seed=3000)
    try:
        num_actions = int(env.action_space.n)
        in_channels = env.observation_space.shape[0]
        environment = env.unwrapped.description()
        if ckpt and ckpt.get("environment"):
            for key in ("action_vectors", "action_labels"):
                if ckpt["environment"][key] != environment[key]:
                    raise ValueError("Environment action mapping differs from checkpoint")
        model = ActorCritic(in_channels=in_channels, num_actions=num_actions).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
        if ckpt:
            model.load_state_dict(ckpt["model_state"])
            optimizer.load_state_dict(ckpt["optimizer_state"])
    except BaseException:
        env.close()
        raise
    decisions = int(ckpt["decisions"]) if ckpt else 0
    episodes = int(ckpt["episodes"]) if ckpt else 0
    update_count = int(ckpt.get("updates", decisions // cfg.rollout_length)) if ckpt else 0
    elapsed_before = float(ckpt.get("elapsed_seconds", 0)) if ckpt else 0.0
    if ckpt and "elapsed_seconds" not in ckpt:
        # Legacy checkpoints have no timer. Available episode timestamps provide
        # a lower bound, not the duration of every completed optimizer update.
        legacy_log = Path(resume_path).parent / "training_episodes.csv"
        if legacy_log.exists():
            with legacy_log.open(newline="") as handle:
                elapsed_before = max((float(row["elapsed_seconds"]) for row in csv.DictReader(handle)
                                      if int(row["decisions"]) <= decisions), default=0.0)
    session_start_decisions, session_start_updates = decisions, update_count
    last_ckpt_decisions = decisions

    total_params = sum(p.numel() for p in model.parameters())
    print(
        f"Model: in_channels={in_channels}, num_actions={num_actions}, "
        f"parameters={total_params:,}  |  device={device}  |  "
        f"condition={condition}  seed={seed}  budget={budget:,}"
    )

    # Build manifest skeleton; update throughout the run.
    manifest = {
        "run_id":       output.name,
        "status":       "running",
        "started_utc":  _now_utc(),
        "condition":    condition,
        "seed":         seed,
        "budget":       budget,
        "resumed_from": str(resume_path) if resume_path else None,
        "episode_timestamp_precision": "mixed legacy/new" if append and not ckpt.get("schema_version") else "decision",
        "elapsed_time_scope": "saved timer; legacy prefix is a CSV lower bound or unknown",
        "resume_restarts_environment_and_rng": bool(ckpt),
        "previous_manifest": previous_manifest,
        "train_config": asdict(cfg),
        "env_config":   asdict(env_cfg),
        "python":       sys.version,
        "platform":     platform.platform(),
        "device":       str(device),
        "cpu_count":    os.cpu_count(),
        "git_revision": _command_output(["git", "rev-parse", "HEAD"]),
        "git_status":   _command_output(["git", "status", "--porcelain"]),
        "packages":     {p: _pkg(p) for p in ("torch", "vizdoom", "gymnasium", "numpy", "Pillow")},
    }
    manifest_path = output / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    ep_fields  = ["decisions", "episode", "episode_return", "episode_decisions",
                  "episode_ticks", "end_reason", "kills", "health", "elapsed_seconds"]
    upd_fields = ["decisions", "update", "policy_loss", "value_loss", "entropy",
                  "approx_kl", "clip_fraction", "total_loss"]

    # A forked resume starts new logs with cumulative counters.
    ep_mode  = "a" if append else "w"
    upd_mode = "a" if append else "w"

    wall_start = time.perf_counter()

    try:
        manifest["environment"] = env.unwrapped.description()
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

        # Seed the first episode; subsequent resets use seed=None to continue
        # the env's internal RNG stream, keeping the full trajectory reproducible.
        obs, _ = env.reset(seed=seed)

        with (
            (output / "training_episodes.csv").open(ep_mode,  newline="") as ep_fh,
            (output / "training_updates.csv" ).open(upd_mode, newline="") as upd_fh,
        ):
            ep_writer  = csv.DictWriter(ep_fh,  fieldnames=ep_fields)
            upd_writer = csv.DictWriter(upd_fh, fieldnames=upd_fields)
            if not append:
                ep_writer.writeheader()
                upd_writer.writeheader()

            while decisions < budget:
                rollout, obs, completed = _collect_rollout(
                    env, model, obs, device, cfg.rollout_length, cfg.reward_scale)
                decisions    += cfg.rollout_length
                update_count += 1
                elapsed = elapsed_before + time.perf_counter() - wall_start

                # Log completed episodes from this rollout.
                for ep in completed:
                    episodes += 1
                    ep_writer.writerow({
                        "decisions":        decisions - cfg.rollout_length + ep["decision_offset"],
                        "episode":          episodes,
                        "episode_return":   round(ep["episode_return"], 4),
                        "episode_decisions": ep["episode_decisions"],
                        "episode_ticks":    ep["episode_ticks"],
                        "end_reason":       ep["end_reason"],
                        "kills":            ep["kills"],
                        "health":           round(ep["health"], 1),
                        "elapsed_seconds":  round(elapsed, 2),
                    })
                ep_fh.flush()

                advantages, returns = _compute_gae(
                    rollout, model, device, cfg.gamma, cfg.gae_lambda)
                stats = _ppo_update(
                    rollout, advantages, returns, model, optimizer, cfg, device)

                upd_writer.writerow({
                    "decisions": decisions,
                    "update":    update_count,
                    **{k: round(v, 6) for k, v in stats.items()},
                })
                upd_fh.flush()

                # Console progress line.
                session_elapsed = time.perf_counter() - wall_start
                fps = (decisions - session_start_decisions) / session_elapsed if session_elapsed > 0 else 0.0
                if completed:
                    last_ret = completed[-1]["episode_return"]
                    print(
                        f"  decisions={decisions:>8,}  ep={episodes:>5,}  "
                        f"return={last_ret:>8.1f}  "
                        f"kl={stats['approx_kl']:.4f}  "
                        f"ent={stats['entropy']:.3f}  "
                        f"fps={fps:.1f}"
                    )

                # Periodic checkpoint.
                if (decisions - last_ckpt_decisions) >= cfg.checkpoint_interval:
                    ckpt_path = output / f"checkpoint_{decisions:08d}.pt"
                    _save_checkpoint(
                        ckpt_path, model, optimizer, decisions, episodes,
                        cfg, env_cfg, condition, seed, train_cfg_path,
                        update_count, elapsed_before + time.perf_counter() - wall_start, environment)
                    last_ckpt_decisions = decisions
                    print(f"  Checkpoint: {ckpt_path.name}")

        # Final checkpoint — always written regardless of interval.
        final_path = output / "checkpoint_final.pt"
        _save_checkpoint(
            final_path, model, optimizer, decisions, episodes,
            cfg, env_cfg, condition, seed, train_cfg_path,
            update_count, elapsed_before + time.perf_counter() - wall_start, environment)
        print(f"Final checkpoint: {final_path}")

        elapsed = elapsed_before + time.perf_counter() - wall_start
        session_elapsed = time.perf_counter() - wall_start
        summary = {
            "decisions":              decisions,
            "episodes":               episodes,
            "updates":                update_count,
            "wall_seconds":           round(elapsed, 2),
            "session_decisions":      decisions - session_start_decisions,
            "session_updates":        update_count - session_start_updates,
            "session_wall_seconds":   round(session_elapsed, 2),
            "decisions_per_second":   round((decisions - session_start_decisions) / session_elapsed, 1) if session_elapsed > 0 else None,
        }
        (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary, indent=2))

        manifest.update(status="complete", finished_utc=_now_utc(), **summary)

    except BaseException as exc:
        manifest["status"] = "failed"
        manifest["error"]  = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        env.close()
        manifest.setdefault("finished_utc", _now_utc())
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a PPO agent on a ViZDoom scenario.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config", default="configs/train.json",
        help="Training hyperparameter JSON (ignored when --resume is given)")
    parser.add_argument(
        "--condition", choices=CONDITIONS, default="single",
        help="Observation condition (ignored when --resume is given)")
    parser.add_argument(
        "--seed", type=int, default=0,
        help="Training seed for Python/NumPy/PyTorch and first env reset "
             "(ignored when --resume is given)")
    parser.add_argument(
        "--budget", type=int, default=100_000,
        help="Total agent-environment decisions to train for")
    parser.add_argument(
        "--output", default=None,
        help="Output directory; must not exist for fresh runs. "
             "Defaults to the checkpoint's parent directory when --resume is given.")
    parser.add_argument(
        "--resume", default=None, metavar="CHECKPOINT",
        help="Path to checkpoint_*.pt to resume training from")
    parser.add_argument(
        "--device", default=None,
        help="Override device (e.g. cpu, cuda, mps). Default: auto-detect.")
    args = parser.parse_args()

    if args.resume:
        ckpt      = load_checkpoint(args.resume, device="cpu")
        cfg       = TrainConfig(**ckpt["train_config"])
        condition = ckpt["condition"]
        seed      = ckpt["seed"]
        output    = Path(args.output) if args.output else Path(args.resume).parent
        cfg_path  = ckpt.get("train_cfg_path", args.config)
        print(f"Resuming: condition={condition}  seed={seed}  "
              f"budget={args.budget:,}  output={output}")
    else:
        if args.output is None:
            parser.error("--output is required for a fresh training run")
        cfg       = load_train_config(args.config)
        condition = args.condition
        seed      = args.seed
        output    = Path(args.output)
        cfg_path  = args.config

    train(
        cfg=cfg,
        condition=condition,
        seed=seed,
        budget=args.budget,
        output=output,
        train_cfg_path=cfg_path,
        device_override=args.device,
        resume_path=args.resume,
    )


if __name__ == "__main__":
    main()
