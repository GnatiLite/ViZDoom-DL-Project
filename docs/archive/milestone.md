# Current milestone plan

> Archived record. This file preserves earlier statements, including superseded status. Use [current status](../status.md), [protocol](../protocol.md), and [reproduction](../reproduction.md) for current guidance.

> November 4 integration update: Basic is the agreed initial pipeline; Predict Position is the main experiment. See [bug fixes and reproduction status](bugfixes.md) for current fixes, verification, and unresolved cross-machine results. Earlier dated evidence below is retained as history.

Use **one single-frame baseline and one history model**, each at **10,240
training decisions with seed 0**, on Predict Position. Evaluate both on the same
20 development episodes (1000–1019). This is a preliminary H1 comparison.

The current milestone instructions require evaluated baseline results and clear
method implementation progress; method performance results are optional. All
three hypotheses must be described, but completing every ablation is not required
for the milestone. Preserve H2/H3 as planned controlled experiments. The PDF states
November 4, 2026, 11:59 p.m. ET; use that unless Canvas confirms an extension.

## Recover the interrupted baseline

The first run saved:

```text
results/local/predict_full_01/train_single_s0/checkpoint_00010240.pt
```

Rahul interrupted before `checkpoint_00020480.pt` was created. Use the existing
10,240-decision checkpoint. Unsaved progress after it is not recoverable. A failed
training manifest caused by interruption does not invalidate an already-written
checkpoint; record that provenance and require a successful evaluation.
Do not resume the interrupted run, restart the full batch, overwrite it, or
compare the saved baseline to a longer-trained history model.

## Run on Windows in VS Code PowerShell

First update the evaluation branch and check the checkpoint exists:

```powershell
cd C:\Users\Rahul\Deep-Learning-Project
git switch rahul-evaluation
git pull --ff-only origin rahul-evaluation
Test-Path .\results\local\predict_full_01\train_single_s0\checkpoint_00010240.pt
```

The last command should print `True`. If it prints `False`, locate the actual
saved checkpoint before proceeding; the runner will not silently restart it.

Run this one command (no earlier PowerShell variables are needed):

```powershell
.\.venv\Scripts\python.exe -m src.run_milestone --baseline results/local/predict_full_01/train_single_s0/checkpoint_00010240.pt --output results/local/predict_milestone_01 --device cuda
```

The runner:

1. Loads the baseline's saved environment/PPO settings, seed, and actual budget.
2. Creates a separate fresh history run at the same 10,240 decisions.
3. Checks the saved history budget, seed, condition, and settings match.
4. Evaluates each model on all 20 development episodes using deterministic actions.
5. Generates comparison figures, CSV tables, paired H1 differences, and report notes.

It preserves the original checkpoint and interrupted-run logs. A new output
folder is required; failures stop the sequence and remain recorded. If it fails,
keep its outputs and inspect the error before rerunning or choosing another suffix.
All subprocesses use the active interpreter; this works with a Windows venv,
without installing Ubuntu or activating PowerShell scripts.

At the observed 18–22 decisions/second, the fresh history run is approximately
8–10 minutes. Allow extra time for startup, two sets of 20 evaluation episodes,
and plotting. This is an estimate, not a measured total for this runner.

Open results after the command finishes:

```powershell
explorer .\results\local\predict_milestone_01\figures
```

## What to put in the milestone report

| Artifact | Use |
|---|---|
| `figures/results_table.csv` | Model mean returns and budgets |
| `figures/seed_scores.csv` | Episode SD, success rates, and episode lengths |
| `figures/paired_differences.csv` | History-minus-single H1 difference |
| `figures/checkpoint_comparison.png` / `.pdf` | Preliminary matched-budget comparison |
| `eval_single/episodes.csv`, `eval_history/episodes.csv` | Raw supporting episode results |
| `report_notes.md` and manifests | Protocol, provenance, and limits |

Each condition has one evaluated checkpoint, so expect one point per condition;
this is not a learning curve or convergence result. Episode SD is variation over
20 evaluation episodes, not over independently trained models. The across-seed
SD column is blank because there is only one training seed. Report no strong
statistical or generalisation conclusion from this comparison. Null/negative
results are valid preliminary observations.

Describe implemented single/history/repeated/shuffled inputs, checkpoint loading,
the working Basic smoke tests, and the data pipeline as method-progress evidence.
Keep the main text 4–5 pages in the course ICLR template, include a teaser figure
and at least five discussed citations, and explain the evaluation protocol.

## Deferred final-project work

- H1: complete single/history comparisons at three training seeds each, with a
  feasible shared budget selected using pilot learning and throughput.
- H2: train repeated-current-frame controls with matched architecture/budgets.
- H3: train shuffled-history controls, keeping the current frame last.
- Evaluate reserved final episodes 2000–2049 only after freezing the final study.
- Use the corrected resume workflow in `bugfixes.md`; validate PACE
  ICE separately if used. Do not claim those checks or controls are complete.

## Generate the report figures

Update the `rahul-evaluation` branch and run the following from the repository
root in VS Code PowerShell. This reads existing CSVs and performs no new model
training or evaluation:

```powershell
git pull --ff-only origin rahul-evaluation
.\.venv\Scripts\python.exe -m src.plot_report --input results/local/predict_milestone_01 --single-training results/local/predict_full_01/train_single_s0 --output results/local/predict_report_figures_01
explorer .\results\local\predict_report_figures_01
```

The input folder supplies the two evaluation CSVs/manifests and history training
log. `--single-training` points to the original interrupted single-frame run,
either its directory or its `training_episodes.csv`. The script checks the
existing evaluation manifests for protocol compatibility and clips training rows
to the common evaluated budget. The output directory must be new. For a rerun,
change only its suffix, for example to `predict_report_figures_02`.

| Output stem (PNG and vector PDF) | Contents |
|---|---|
| `01_training_progress` | Reward and success curves over the matched budget |
| `02_evaluation_comparison` | Episode returns, success rates, and lengths |
| `03_paired_episode_results` | Episode-seed outcomes and history-minus-single differences |
| `04_training_episode_length` | Mean completed-episode length in each rollout |

`evaluation_summary.csv` contains computed metrics. `data_audit.json` records the
budget/seed/split, excluded training rows, smoothing window, and matching outcome
pairs. `figure_captions.md` supplies captions and interpretation limits. Use the
first two figures if space is limited. The other two are optional diagnostics.

Curves use trailing means over up to 20 training episodes, displayed once per
distinct logged decision to remove repeated-x vertical jumps. Legacy episode logs use rollout boundaries; new logs use exact episode-end decisions. `--window` changes only
that training smoothing. No evaluation learning curve or across-training-seed
uncertainty is inferred from a single checkpoint/seed. Matching outcomes cannot
explain policy behaviour without action traces.

If using the previously created four-CSV ZIP instead of the original folders:

```powershell
.\.venv\Scripts\python.exe -m src.plot_report --input results/local/report_plot_data_01.zip --output results/local/predict_report_figures_zip_01
```

ZIP input verifies CSV metadata; it cannot check environment provenance because
that archive does not contain the evaluation manifests. All plotted numbers,
percentage labels, pairing counts, and captions are computed from the selected
CSVs rather than hardcoded to this milestone's observed 50% success.
