"""Check milestone orchestration without spending simulator/training time."""
from dataclasses import asdict
import json
from pathlib import Path
import subprocess

import pytest
import torch

from src.env import EnvConfig
from src.run_milestone import read_baseline, run_milestone
from src.train import TrainConfig


@pytest.fixture
def baseline(tmp_path):
    path = tmp_path / "checkpoint_00010240.pt"
    torch.save({"condition": "single", "seed": 0, "decisions": 10240,
                "env_config": asdict(EnvConfig(scenario="predict_position")),
                "train_config": asdict(TrainConfig(checkpoint_interval=10000)),
                "model_state": {}}, path)
    return path


def test_reuses_budget_and_saved_config_without_resume(baseline, tmp_path, monkeypatch):
    calls = []
    def fake_command(*args):
        args = list(map(str, args))
        calls.append(args)
        if args[0] == "src.train":
            config = json.loads(Path(args[args.index("--config") + 1]).read_text())
            checkpoint = torch.load(baseline, weights_only=False)
            checkpoint.update(condition="history", train_config=config)
            output = Path(args[args.index("--output") + 1])
            output.mkdir()
            torch.save(checkpoint, output / "checkpoint_final.pt")
    monkeypatch.setattr("src.run_milestone.run_command", fake_command)
    output = tmp_path / "milestone"
    before = baseline.read_bytes()
    run_milestone(baseline, output, device="cpu")
    assert baseline.read_bytes() == before
    assert len(calls) == 4
    assert calls[0][calls[0].index("--budget") + 1] == "10240"
    assert calls[0][calls[0].index("--seed") + 1] == "0"
    assert "--resume" not in calls[0]
    for call in calls[1:3]:
        assert call[call.index("--split") + 1] == "dev"
        assert call[call.index("--episodes") + 1] == "20"
    config = json.loads((output / "train_config.json").read_text())
    assert config["checkpoint_interval"] == 10000
    assert json.loads(Path(config["env_config"]).read_text())["scenario"] == "predict_position"
    assert json.loads((output / "manifest.json").read_text())["status"] == "complete"
    assert "one training seed" in (output / "report_notes.md").read_text()
    with pytest.raises(FileExistsError):
        run_milestone(baseline, output)


def test_failure_stops_before_evaluation(baseline, tmp_path, monkeypatch):
    def fail(*args):
        raise subprocess.CalledProcessError(1, "train")
    monkeypatch.setattr("src.run_milestone.run_command", fail)
    output = tmp_path / "failed"
    with pytest.raises(subprocess.CalledProcessError):
        run_milestone(baseline, output)
    assert json.loads((output / "manifest.json").read_text())["status"] == "failed"


def test_missing_or_wrong_baseline_is_rejected(baseline, tmp_path):
    with pytest.raises(FileNotFoundError):
        read_baseline(tmp_path / "missing.pt")
    checkpoint = torch.load(baseline, weights_only=False)
    checkpoint["condition"] = "history"
    torch.save(checkpoint, baseline)
    with pytest.raises(ValueError, match="single-frame"):
        read_baseline(baseline)
