"""Checkpoint round trips and metric/plot checks without launching Doom."""
from dataclasses import asdict
import json

import gymnasium as gym
import numpy as np
import pytest
import torch

from src.env import EnvConfig
from src.evaluate import evaluate, summarize
from src.model import ActorCritic
from src.plot_results import aggregate_scores, load_evaluations, paired_scores, plot_results
from src.train import TrainConfig


@pytest.fixture(autouse=True)
def one_torch_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


class EvaluationEnv:
    """Two-step episodes, alternating natural termination and external cutoff."""
    def __init__(self, config, condition, root):
        self.config = config
        self.condition = condition
        self.observation_space = gym.spaces.Box(0, 255, (1 if condition == "single" else 4, 84, 84), np.uint8)
        self.action_space = gym.spaces.Discrete(4)
        self.unwrapped = self
        self.cfg_path = root / "basic.cfg"
        self.cfg_path.write_text("test config")
        self.cfg_path.with_suffix(".wad").write_bytes(b"test map")
        self.closed = False
        self.seeds = []
        self.actions = []

    def description(self):
        return {"config": asdict(self.config), "action_vectors": [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]],
                "action_labels": ["NOOP", "MOVE_LEFT", "MOVE_RIGHT", "ATTACK"],
                "observation": "uint8 CHW"}

    def reset(self, *, seed):
        self.seeds.append(seed)
        self.steps = 0
        return np.full(self.observation_space.shape, 255, np.uint8), {}

    def step(self, action):
        self.actions.append(action)
        self.steps += 1
        done = self.steps == 2
        natural = self.seeds[-1] % 2 == 0
        info = {"engine_total_reward": float(self.steps), "episode_decisions": self.steps,
                "episode_ticks": 4 * self.steps, "kills": int(done and natural), "health": 100.0,
                "end_reason": "terminal" if natural else "time_limit"}
        return np.full(self.observation_space.shape, 128, np.uint8), 1.0, done and natural, done and not natural, info

    def close(self):
        self.closed = True


@pytest.fixture
def run_evaluation(tmp_path, monkeypatch):
    environments = []
    def factory(config, condition, shuffle_seed):
        env = EvaluationEnv(config, condition, tmp_path)
        environments.append(env)
        return env
    monkeypatch.setattr("src.evaluate.make_env", factory)
    original = ActorCritic.forward
    def check_input(self, obs):
        assert obs.dtype == torch.uint8
        return original(self, obs)
    monkeypatch.setattr(ActorCritic, "forward", check_input)

    def run(condition="single", seed=0, decisions=512, name="eval", **kwargs):
        model = ActorCritic(1 if condition == "single" else 4, 4)
        with torch.no_grad():
            model.policy_head.weight.zero_()
            model.policy_head.bias.copy_(torch.tensor([0.0, 0.0, 0.0, 5.0]))
        checkpoint = tmp_path / f"{name}.pt"
        torch.save({"model_state": model.state_dict(), "in_channels": model.in_channels,
                    "num_actions": 4, "condition": condition, "seed": seed, "decisions": decisions,
                    "env_config": asdict(EnvConfig()), "train_config": asdict(TrainConfig())}, checkpoint)
        output = tmp_path / name
        result = evaluate(checkpoint, output, episodes=2, **kwargs)
        return checkpoint, output, result, environments[-1]
    return run


@pytest.mark.parametrize("condition", ["single", "history", "repeated", "shuffled"])
def test_checkpoint_round_trip_and_episode_metrics(run_evaluation, condition):
    checkpoint, output, summary, env = run_evaluation(condition)
    assert summary["mean_return"] == 2.0
    assert summary["episode_return_sample_sd"] == 0.0
    assert summary["success_rate"] == 0.5
    assert summary["terminated_episodes"] == summary["truncated_episodes"] == 1
    assert env.seeds == [1000, 1001]
    assert env.actions == [3, 3, 3, 3]
    assert env.closed
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["status"] == "complete"
    assert manifest["env_config"] == asdict(EnvConfig())
    assert not manifest["training_action_mapping_verified"]
    with pytest.raises(FileExistsError):
        evaluate(checkpoint, output, episodes=2)


def test_final_seeds_and_failed_run_manifest(run_evaluation, monkeypatch, tmp_path):
    _, _, _, env = run_evaluation(split="final")
    assert env.seeds == [2000, 2001]
    def bad_step(self, action):
        raise RuntimeError("episode failed")
    monkeypatch.setattr(EvaluationEnv, "step", bad_step)
    with pytest.raises(RuntimeError, match="episode failed"):
        run_evaluation(name="failure")
    manifest = json.loads((tmp_path / "failure" / "manifest.json").read_text())
    assert manifest["status"] == "failed"
    assert manifest["completed_episodes"] == 0


def test_invalid_episode_counts(tmp_path):
    for split, count in [("dev", 21), ("final", 51), ("dev", 0)]:
        with pytest.raises(ValueError):
            evaluate(tmp_path / "missing.pt", tmp_path / "output", split, count)


def test_metric_aggregation_uses_models_not_pooled_episodes():
    scores = [{"condition": condition, "training_seed": seed, "checkpoint_decisions": 512,
               "eval_split": "dev", "episodes": 2, "mean_return": mean,
               "mean_episode_ticks": 8, "success_rate": 0.5}
              for condition, seed, mean in [("single", 0, 0), ("single", 1, 10),
                                             ("history", 0, 3), ("history", 1, 15)]]
    rows = {r["condition"]: r for r in aggregate_scores(scores)}
    assert rows["single"]["mean_return"] == 5
    assert rows["single"]["training_seed_sample_sd"] == pytest.approx(np.sqrt(50))
    assert [r["history_minus_single"] for r in paired_scores(scores)] == [3, 5]
    assert aggregate_scores(scores[:1])[0]["training_seed_sample_sd"] == ""
    with pytest.raises(ValueError):
        summarize([])


def test_plot_outputs_and_protocol_validation(run_evaluation, tmp_path):
    paths = [run_evaluation(condition=c, seed=s, name=f"{c}_{s}")[1]
             for c in ("single", "history") for s in (0, 1)]
    output = tmp_path / "plots"
    plot_results(paths, output)
    for name in ("seed_scores.csv", "results_table.csv", "paired_differences.csv",
                 "evaluation_curve.png", "evaluation_curve.pdf", "checkpoint_comparison.png",
                 "checkpoint_comparison.pdf", "plot_manifest.json"):
        assert (output / name).stat().st_size > 0
    assert load_evaluations(paths)[0][0]["mean_return"] == 2
    with pytest.raises(ValueError, match="Duplicate"):
        load_evaluations([paths[0], paths[0]])
    manifest_path = paths[-1] / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["env_config"]["action_repeat"] = 2
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Incompatible"):
        load_evaluations(paths)


def test_training_only_plot_and_unmatched_budgets(run_evaluation, tmp_path):
    training = tmp_path / "training"
    training.mkdir()
    (training / "training_episodes.csv").write_text(
        "decisions,episode_return\n256,1\n256,2\n512,3\n")
    plot_results([], tmp_path / "training_plot", [training], window=2)
    assert (tmp_path / "training_plot" / "training_curve.png").exists()
    a = run_evaluation(name="a", condition="single", decisions=512)[1]
    b = run_evaluation(name="b", condition="history", decisions=1024)[1]
    output = tmp_path / "unmatched"
    plot_results([a, b], output)
    assert not (output / "checkpoint_comparison.png").exists()
    assert not (output / "paired_differences.csv").exists()


def test_all_three_hypothesis_outputs(run_evaluation, tmp_path):
    paths = [run_evaluation(condition=c, name=f"hyp_{c}")[1]
             for c in ("single", "history", "repeated", "shuffled")]
    output = tmp_path / "hypothesis_plots"
    plot_results(paths, output)
    import csv
    with (output / "hypothesis_differences.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert [r["hypothesis"] for r in rows] == ["H1", "H2", "H3"]
    assert all(float(r["return_difference"]) == 0 for r in rows)
    with (output / "hypothesis_summary.csv").open() as handle:
        summary = list(csv.DictReader(handle))
    assert all(r["paired_training_seed_sample_sd"] == "" for r in summary)
    assert (output / "hypothesis_comparison_512.png").stat().st_size > 0
