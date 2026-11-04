"""Report figures must use real CSV metrics and a matched training budget."""
import csv
import io
import json
import zipfile

import pytest

from src.plot_report import load_data, plot_report, prepare_data


@pytest.fixture
def csv_data():
    data = {}
    for condition in ("single", "history"):
        success = [0, 1, 0] if condition == "single" else [0, 1, 1]
        data["eval_" + condition] = [
            {"condition": condition, "training_seed": "0", "checkpoint_decisions": "512",
             "eval_split": "dev", "eval_episode_seed": str(1000 + i),
             "episode_return": str(float(s)), "episode_decisions": "10", "episode_ticks": "40",
             "terminated": "True", "truncated": "False", "kills": str(s), "health": "100",
             "success": str(s), "end_reason": "terminal"}
            for i, s in enumerate(success)]
        data["training_" + condition] = [
            {"decisions": str(decisions), "episode_return": str(float(s)), "kills": str(s), "episode_ticks": "40"}
            for decisions, s in [(256, 0), (256, 1), (512, 1), (512, 0), (768, 1)]]
    return data


def csv_text(rows):
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue()


@pytest.fixture
def csv_zip(csv_data, tmp_path):
    path = tmp_path / "metrics.zip"
    with zipfile.ZipFile(path, "w") as archive:
        for name, rows in csv_data.items():
            archive.writestr(name + ".csv", csv_text(rows))
    return path


def test_common_budget_and_computed_metrics(csv_data):
    _, trends, summary, audit = prepare_data(csv_data, window=2)
    assert audit["excluded_training_rows"] == {"single": 1, "history": 1}
    assert audit["identical_episode_pairs"] == 2
    assert summary[0]["success_rate"] == pytest.approx(1 / 3)
    assert summary[1]["success_rate"] == pytest.approx(2 / 3)
    assert trends["single"][0].tolist() == [256, 512]
    assert trends["single"][1] == [0.5, 0.5]


def test_rejects_unmatched_or_missing_metrics(csv_data):
    with pytest.raises(ValueError, match="positive"):
        prepare_data(csv_data, window=0)
    csv_data["eval_history"][0]["eval_episode_seed"] = "2000"
    with pytest.raises(ValueError, match="share budget"):
        prepare_data(csv_data)


def test_zip_generates_all_figures_and_audit(csv_zip, tmp_path):
    output = tmp_path / "figures"
    audit = plot_report(csv_zip, output, window=2)
    assert audit["identical_episode_pairs"] == 2
    for name in ("01_training_progress", "02_evaluation_comparison",
                 "03_paired_episode_results", "04_training_episode_length"):
        for extension in ("png", "pdf"):
            assert (output / f"{name}.{extension}").stat().st_size > 0
    with (output / "evaluation_summary.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert float(rows[1]["success_rate"]) == pytest.approx(2 / 3)
    assert json.loads((output / "data_audit.json").read_text())["training_decisions"] == 512
    assert "2/3 pairs match" in (output / "figure_captions.md").read_text()
    with pytest.raises(FileExistsError):
        plot_report(csv_zip, output)


@pytest.mark.parametrize("suffix", ["", "_final"])
def test_native_folder_paths(csv_data, tmp_path, monkeypatch, suffix):
    for condition in ("single", "history"):
        folder = tmp_path / ("eval_" + condition + suffix)
        folder.mkdir()
        (folder / "episodes.csv").write_text(csv_text(csv_data["eval_" + condition]))
    single = tmp_path / "original_single"
    history = tmp_path / "train_history"
    for condition, path in (("single", single), ("history", history)):
        path.mkdir()
        (path / "training_episodes.csv").write_text(csv_text(csv_data["training_" + condition]))
    calls = []
    monkeypatch.setattr("src.plot_report.load_evaluations", lambda paths: calls.append(paths))
    data = load_data(tmp_path, single_training=single)
    assert data == csv_data
    assert calls == [[tmp_path / ("eval_single" + suffix), tmp_path / ("eval_history" + suffix)]]


def test_duplicate_or_incomplete_archive(tmp_path):
    archive = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("eval_single.csv", "condition\nsingle\n")
    with pytest.raises(ValueError, match="must contain"):
        load_data(archive)


def test_episode_need_not_end_exactly_at_checkpoint_budget(csv_data):
    for condition in ('single', 'history'):
        for row, decision in zip(csv_data['training_' + condition], [12, 240, 300, 490, 700]):
            row['decisions'] = str(decision)
    _, trends, _, audit = prepare_data(csv_data)
    assert trends['single'][0].tolist() == [12, 240, 300, 490]
    assert audit['last_completed_episode_decisions']['single'] == 490
