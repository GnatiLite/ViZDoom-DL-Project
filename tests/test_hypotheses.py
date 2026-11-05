"""Matched controls must be trained/evaluated before reporting H2/H3 effects."""
from dataclasses import asdict
import json
from pathlib import Path
import subprocess

import numpy as np
import pytest
import torch

from src.env import EnvConfig
from src.plot_results import hypothesis_scores, plot_hypotheses, summarize_hypotheses
from src.run_hypotheses import check_checkpoint, run_hypotheses
from src.train import TrainConfig


@pytest.fixture
def checkpoints(tmp_path):
    paths = {}
    template = {"model_state": {}, "seed": 0, "decisions": 10240, "num_actions": 4,
                "env_config": asdict(EnvConfig(scenario="predict_position")),
                "train_config": asdict(TrainConfig(checkpoint_interval=10000))}
    for condition in ("single", "history", "repeated", "shuffled"):
        path = tmp_path / f"{condition}.pt"
        torch.save(dict(template, condition=condition, in_channels=1 if condition == "single" else 4), path)
        paths[condition] = path
    return paths


def test_runner_trains_only_missing_controls(checkpoints, tmp_path, monkeypatch):
    calls = []
    def fake_command(*args):
        args = list(map(str, args))
        calls.append(args)
        if args[0] == "src.train":
            condition = args[args.index("--condition") + 1]
            assert args[args.index("--budget") + 1] == "10240"
            assert "--resume" not in args
            config = json.loads(Path(args[args.index("--config") + 1]).read_text())
            ckpt = torch.load(checkpoints[condition], weights_only=False)
            ckpt["train_config"] = config
            run = Path(args[args.index("--output") + 1])
            run.mkdir()
            torch.save(ckpt, run / "checkpoint_final.pt")
    monkeypatch.setattr("src.run_hypotheses.run_command", fake_command)
    output = tmp_path / "all_hypotheses"
    before = {c: p.read_bytes() for c, p in checkpoints.items()}
    run_hypotheses(checkpoints["single"], output, history=checkpoints["history"], device="cpu")
    training = [a for a in calls if a[0] == "src.train"]
    assert [a[a.index("--condition") + 1] for a in training] == ["repeated", "shuffled"]
    evaluation = [a for a in calls if a[0] == "src.evaluate"]
    assert len(evaluation) == 4
    assert all(a[a.index("--split") + 1] == "dev" for a in evaluation)
    assert all(a[a.index("--episodes") + 1] == "20" for a in evaluation)
    assert all(p.read_bytes() == before[c] for c, p in checkpoints.items())
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["status"] == "complete"
    assert manifest["completed_training_conditions"] == ["repeated", "shuffled"]
    assert manifest["completed_evaluation_conditions"] == ["single", "history", "repeated", "shuffled"]


def test_reuse_all_checkpoints_and_reject_mismatch(checkpoints, tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr("src.run_hypotheses.run_command", lambda *a: calls.append(a))
    run_hypotheses(checkpoints["single"], tmp_path / "reused", history=checkpoints["history"],
                   repeated=checkpoints["repeated"], shuffled=checkpoints["shuffled"])
    assert not any(a[0] == "src.train" for a in calls)
    baseline = torch.load(checkpoints["single"], weights_only=False)
    bad = torch.load(checkpoints["history"], weights_only=False)
    bad["decisions"] = 20480
    torch.save(bad, checkpoints["history"])
    with pytest.raises(ValueError, match="protocol"):
        check_checkpoint(checkpoints["history"], baseline, "history")
    with pytest.raises(ValueError):
        run_hypotheses(checkpoints["single"], tmp_path / "bad", history=checkpoints["history"])
    assert not (tmp_path / "bad").exists()


def test_failure_manifest_preserves_reused_files(checkpoints, tmp_path, monkeypatch):
    def fail(*args):
        raise subprocess.CalledProcessError(1, "train")
    monkeypatch.setattr("src.run_hypotheses.run_command", fail)
    output = tmp_path / "failure"
    with pytest.raises(subprocess.CalledProcessError):
        run_hypotheses(checkpoints["single"], output, history=checkpoints["history"])
    assert json.loads((output / "manifest.json").read_text())["status"] == "failed"
    assert checkpoints["history"].exists()


def test_three_hypothesis_effects_are_paired_by_seed_and_budget(tmp_path):
    scores = [{"condition": c, "training_seed": seed, "checkpoint_decisions": 10240,
               "eval_split": "dev", "episodes": 20, "mean_return": value,
               "success_rate": 0.5}
              for seed in (0, 1) for c, value in
              {"single": 1 + seed, "history": 4 + 2 * seed,
               "repeated": 2 + seed, "shuffled": 3 + seed}.items()]
    rows = hypothesis_scores(scores)
    assert [(r["hypothesis"], r["return_difference"]) for r in rows] == [
        ("H1", 3), ("H2", 2), ("H3", 1), ("H1", 4), ("H2", 3), ("H3", 2)]
    summary = summarize_hypotheses(rows)
    assert summary[0]["mean_return_difference"] == 3.5
    assert summary[0]["paired_training_seed_sample_sd"] == pytest.approx(np.sqrt(0.5))
    assert summarize_hypotheses(rows[:1])[0]["paired_training_seed_sample_sd"] == ""
    assert hypothesis_scores([s for s in scores if s["condition"] == "history"]) == []
    plot_hypotheses(rows, tmp_path)
    assert (tmp_path / "hypothesis_comparison_10240.png").stat().st_size > 0
    with pytest.raises(ValueError, match="Duplicate"):
        hypothesis_scores(scores + scores[:1])
    # Different budgets cannot be paired even when the seed ID matches.
    scores[0]["checkpoint_decisions"] = 20480
    assert len(hypothesis_scores(scores)) == 5
