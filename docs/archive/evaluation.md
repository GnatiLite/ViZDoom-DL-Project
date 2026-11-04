# Evaluation and results: Rahul's workflow

> Archived record. This file preserves earlier statements, including superseded status. Use [current status](../status.md), [protocol](../protocol.md), and [reproduction](../reproduction.md) for current guidance.

> November 4 integration update: Basic is the agreed initial pipeline; Predict Position is the main experiment. See [bug fixes and reproduction status](bugfixes.md) for current fixes, verification, and unresolved cross-machine results. Earlier dated evidence below is retained as history.

**Current milestone priority:** follow [the short milestone workflow](milestone.md).
Reuse the existing 10,240-decision single-frame checkpoint; train only history
to the same budget, then evaluate 20 development episodes each. Three-seed
replications, repeated/shuffled controls, and reserved final evaluation are deferred.
The sections below retain the general full-project interfaces.

The shared pipeline uses **Basic for initial validation** and **Predict Position
for the main experiment**. The training resume/counter/logging fixes discussed in
review remain deferred. Use fresh runs for the comparison. Evaluation reads the
resolved environment configuration stored in each checkpoint, not a config file
that may have changed since training.

## 1. Validate the Basic pipeline

From the repository root, with the project environment activated:

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python -m src.train --condition single --seed 0 --budget 512 --output results/local/basic_single_smoke_01
python -m src.evaluate --checkpoint results/local/basic_single_smoke_01/checkpoint_final.pt --episodes 2 --output results/local/basic_single_eval_01
python -m src.train --condition history --seed 0 --budget 512 --output results/local/basic_history_smoke_01
python -m src.evaluate --checkpoint results/local/basic_history_smoke_01/checkpoint_final.pt --episodes 2 --output results/local/basic_history_eval_01
python -m src.plot_results --evaluations results/local/basic_single_eval_01 results/local/basic_history_eval_01 --training results/local/basic_single_smoke_01 results/local/basic_history_smoke_01 --output results/local/basic_figures_01
```

Every output directory must be new. The evaluator defaults to CPU; `--device cuda`
or `--device mps` selects another available device. These short runs check the
pipeline, not useful learning. A single checkpoint is one evaluation point.
For checks without launching ViZDoom, run `python -m pytest -q -m 'not integration'`.
The evaluation tests use real PyTorch checkpoints and a small synthetic environment;
the existing integration tests launch the actual simulator.

## 2. Run the main scenario

`configs/train_predict_position.json` copies the current Basic PPO settings and
changes only the environment config path. The common final budget still needs a
feasibility pilot and team agreement. These 512-decision commands are smoke tests:

```bash
python -m src.train --config configs/train_predict_position.json --condition single --seed 2 --budget 512 --output results/local/predict_single_s2_smoke_01
python -m src.train --config configs/train_predict_position.json --condition history --seed 2 --budget 512 --output results/local/predict_history_s2_smoke_01
```

Use the agreed common budget for the actual six primary runs: `single` and
`history`, each at seeds 0, 1, and 2. Seed 2 is Rahul's suggested allocation;
confirm who runs each pair. Do not tune each replication independently.
PACE ICE validation remains pending; CPU checks do not establish cluster support.

## 3. Evaluate checkpoints

```bash
python -m src.evaluate --checkpoint results/local/predict_single_s2_smoke_01/checkpoint_final.pt --split dev --output results/local/predict_single_s2_dev_01
python -m src.evaluate --checkpoint results/local/predict_history_s2_smoke_01/checkpoint_final.pt --split dev --output results/local/predict_history_s2_dev_01
```

| Setting | Convention |
|---|---|
| Development episodes | Seeds 1000–1019, 20 episodes by default |
| Final episodes | Seeds 2000–2049, 50 episodes by default |
| Action selection | Highest-probability action, identical across learned conditions |
| Pixels | uint8 CHW, normalised exactly once inside ActorCritic |
| Episode ending | Stop on termination or truncation; reset history each episode |
| Return | Undiscounted sum of raw rewards, checked against engine accounting |
| Success | At least one kill for Basic/Predict Position; not defined for Take Cover |
| Primary checkpoint | Final checkpoint at the same actual decision budget |

`--episodes` permits a prefix of the chosen split for smoke tests. Use the full
list for the agreed final protocol. Changing seed IDs does not guarantee new maps.
Do not use final episodes to tune the model or select checkpoints.

Each evaluation saves `episodes.csv`, `summary.json`, and `manifest.json`.
The manifest identifies the checkpoint by SHA-256, its training seed and budget,
resolved configs, evaluation seeds, action mapping, scenario/source hashes,
versions, and completion/failure status. Load only trusted team checkpoints.
The existing trainer does not embed historical action vectors or source hashes
in its checkpoint. For those checkpoints the evaluator records
`training_action_mapping_verified: false`; review the training revision against
the recorded evaluation mapping. Matching action counts alone does not verify
historical action meanings. This addition does not change the trainer.

## 4. Regenerate figures and tables

Pass the exact evaluation folders you intend to compare:

```bash
python -m src.plot_results --evaluations results/local/predict_single_s2_dev_01 results/local/predict_history_s2_dev_01 --output results/local/predict_figures_01
```

Add the other seed folders to the same command when available. Outputs include:

- `seed_scores.csv`: episode mean/SD and task outcomes for each trained checkpoint.
- `results_table.csv`: mean and sample SD across trained-model episode means,
  with training seed IDs, episode counts, and budgets explicitly retained.
- `paired_differences.csv`: history minus single mean return for each matched
  training seed and checkpoint budget, when matched pairs exist.
- `evaluation_curve.png` / `.pdf`: actual checkpoint evaluations; faint individual
  seed traces and mean ±1 sample SD across training seeds. One seed gets no band.
- `checkpoint_comparison.png` / `.pdf`: seed-level points and mean ±1 seed SD at
  the largest shared budget with matching training seed IDs. Omitted when no such
  budget exists. Its chosen budget is recorded in `plot_manifest.json`.
- `plot_manifest.json`: inputs, protocol, aggregation, and smoothing conventions.

To make evaluation learning curves, evaluate periodic `checkpoint_XXXXXXXX.pt`
files on the same development episodes and include those folders alongside the
final checkpoint evaluations. The script reads the actual saved decision counts;
checkpoint intervals are rounded to rollout boundaries by the existing trainer.
Do not include periodic and final copies of the same seed/condition/budget twice.
Tables retain each budget separately. Do not call the largest common checkpoint
comparison a final result unless it is the agreed fixed-budget final checkpoint.

The script rejects failed or duplicate evaluations and incompatible environment,
PPO, preprocessing, action, split, or evaluation-seed settings. Plot Basic and
Predict Position separately. Random collector folders use a different manifest
schema and are not accepted as learned-policy inputs; retain their baseline
statistics from the preserved raw B0 CSVs and label episode SD separately.

Optional `--training` folders add `training_curve.png` / `.pdf`. `--window 20`
sets its trailing episode mean. These are exploratory training rewards, distinct
from deterministic evaluation. Existing episode timestamps have rollout-level
precision; that deferred training issue is unchanged. Training-only plotting also
works by supplying `--training` without `--evaluations`.

With three trained seeds, show all seed scores and paired differences. Episode
variability is not training-seed variability. Missing seed SD is left blank for
one-seed results; no significance test or confidence claim is invented.

## Validation for this addition

Recorded November 3, 2026. `python -m pytest -q -m 'not integration'` passed
**19 tests**, with seven native integration cases deselected. The new checks cover
real checkpoint reconstruction for all four conditions, deterministic inference,
development/final seeds, both ending flags, reward summaries, failed-run records,
overwrite protection, across-seed aggregation, paired differences, protocol
mismatches, and figure/table generation. Both CLI help commands and compilation
also passed. Test observations and returns are synthetic, not research results.

Attempting the full suite in this execution environment crashed inside the native
ViZDoom initialisation at `DoomGame.init()`, including the pre-existing environment
test. Consequently this addition has not completed a native simulator smoke run
here. Re-run the Basic commands above on the team's known-working CPU machine,
then validate PACE ICE separately. Earlier teammate CPU training/checkpoint checks
remain evidence for the existing pipeline, not for these newly added scripts.

## Teammate validation update

Rahul reported that the original 26-test suite passed on native Windows in
26.81 seconds with Python 3.12, PyTorch 2.11.0+cu128, and an RTX 5070 Ti.
Both Basic conditions trained for 512 decisions, saved checkpoints, and completed
two development evaluation episodes. Both returned -300 with zero success.
These are pipeline smoke checks, not evidence of improvement. The milestone
runner added afterward has separate synthetic orchestration checks; it has not
yet been run end-to-end on Rahul's machine. PACE ICE remains unvalidated.
