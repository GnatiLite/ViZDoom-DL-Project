# Training fixes and reproduction status — November 4, 2026

> Archived record. This file preserves earlier statements, including superseded status. Use [current status](../status.md), [protocol](../protocol.md), and [reproduction](../reproduction.md) for current guidance.

Basic is the agreed initial pipeline scenario. Predict Position is the agreed
main experiment. Take Cover is optional exploration, not the primary experiment.
Caleb's CNN/PPO and Rahul's evaluation/plotting code are implemented. Final budget,
paired training-seed assignments and the complete experiment protocol still need
team freeze. Earlier dated validation entries describe earlier revisions.

## Fixed in this review

| Problem | Corrected behavior |
|---|---|
| Resume reloads `train_config.env_config`, which may be changed, deleted, or a Windows-only path | Resume constructs the environment from the checkpoint's saved `env_config`; saved PPO config, condition and seed also take precedence |
| Resume resets PPO update numbering | Checkpoints save cumulative updates; legacy checkpoints infer updates from decisions/rollout length |
| Resume divides lifetime decisions by the new session's duration | Throughput uses session decisions/session time, including collection and optimization; summary reports both session and cumulative counters |
| Episode decisions all point to rollout end | Each episode logs its actual ending decision; `elapsed_seconds` still records collection completion time for that rollout |
| Resume appends conflicting rows after recovery from an older checkpoint | In-place resume requires matching log endpoints; otherwise use a new output directory without modifying original logs |
| Resume overwrites earlier manifest provenance | In-place resume retains the previous manifest inside `previous_manifest`; forked resume records its source checkpoint path |
| Checkpoints omit action meanings | New checkpoints save action labels and vectors; trainer/evaluator verify both, not only the number of actions |
| Invalid PPO settings fail late; singleton advantage normalization produces NaN | Validate positive integer counts and finite numeric settings; singleton normalization is finite while ordinary multi-sample normalization is unchanged; reject non-finite losses/gradient norms |
| Checkpoint consumers use unrestricted pickle loading | Shared restricted loader supports legacy NumPy scalar action counts; new checkpoints save ordinary Python integers |
| Report plotter requires an episode to end exactly at checkpoint budget | Accept completed episodes up to the budget; audit records the last completed episode decision; captions distinguish legacy rollout timestamps from exact new timestamps |

PyTorch minimum is now 2.6 for the shared restricted loader API. The already
installed WSL PyTorch 2.15.0+cu132 satisfies it. No package upgrade was performed.
The setup examples no longer hard-code an old CUDA wheel or use an unquoted
`>=` shell expression. Downloaded `results/comparison_share_*/` directories and
Windows `:Zone.Identifier` sidecars are ignored; the shared files remain intact.

## Resume and checkpoint contract

Run from the repository root with `.venv` activated. Budget always means the
**cumulative** target decisions, rounded up to a whole rollout. It must exceed
the saved checkpoint count.

Resume the latest checkpoint when its log endpoints match:

```bash
python -m src.train --resume results/local/my_run/checkpoint_final.pt --budget 20480 --device cuda
```

Resume an older/interrupted/shared checkpoint into a **new** directory:

```bash
python -m src.train --resume results/experiments/rahul_predict_seed0/single/checkpoint_00010240.pt --budget 20480 --output results/local/single_resume_01 --device cuda
```

The original JSON path is provenance only during resume; it need not exist.
A fork's CSVs contain only new work, with cumulative decision/episode/update
indices. Do not label them as complete learning curves without the source logs.
New checkpoints add `schema_version=2`, `updates`, `elapsed_seconds`, and
`environment` to the existing keys. Legacy checkpoints remain loadable.

This is model/optimizer continuation, **not exact trajectory continuation**:
the environment, unfinished episode, and random streams restart from the training
seed. Legacy checkpoints have no complete wall timer; use the last available
pre-checkpoint episode timestamp as a lower bound, or zero when unavailable.
`wall_seconds` carries that timing prefix; `session_wall_seconds` and
`decisions_per_second` describe the current session. Old CSV rows are preserved,
including their original coarse timestamps or earlier numbering defects.

For fair final comparisons, train both conditions fresh using the same corrected
revision, environment, budget and seed list. Do not compare a resumed condition
against an uninterrupted condition as though their training protocols matched.
Keep Rahul's original preliminary artifacts as historical evidence.

## Verification

See the final test result recorded below. Regression tests cover:

- terminal versus truncated GAE and bootstrap observations;
- finite singleton PPO updates and invalid/non-finite inputs;
- episode decision offsets, update counts and session throughput;
- resume after deleting the original config, checkpoint/log conflict rejection,
  forked resume, legacy checkpoint timing and update inference;
- restricted legacy checkpoint loading and rejection of unsupported globals;
- report generation when no episode ends exactly at the evaluated budget.

Reproduce the suite with:

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m pytest -q
python -m pip check
```

Small CPU smoke jobs validate mechanics only, not learned performance. CUDA
availability was confirmed by Tam on the RTX 4060 Laptop GPU. These changes do
not establish PACE ICE or macOS runtime validation.

## Unresolved: Rahul's Windows scores versus Tam's WSL replay

The shared checkpoints are distinct models, both at 10,240 decisions and training
seed 0. Their saved Windows evaluation has 20 development episodes per model,
mean return **0.4465**, and **10/20 successes (50%)** for each condition.
Tam's WSL replay gives **−0.00805** and **1/20 successes (5%)** for each condition,
on both CPU and CUDA. All outcome summary statistics match between the WSL CPU
and CUDA runs except runtime. Thus changing CPU to GPU did not resolve it.

Matching evaluation outcomes do not prove the models are identical. Local action
traces showed predominantly firing after an initial turn; the history model also
used occasional no-ops. The original Windows action traces are not available.
Asset/source checks found line-ending differences in text and matching map bytes;
these checks do not establish identical simulator behavior across platforms.

No root cause or corrective patch for this score discrepancy is established.
Trainer resume/logging fixes do not retroactively explain those evaluations.
Next: rerun these exact checkpoints on the original Windows environment, compare
initial frames and per-decision actions/rewards for the same development seeds,
and record simulator, PyTorch, OS and device versions. Preserve both result sets;
do not pool their scores or present either as cross-platform replication.
Reserved final seeds 2000–2049 remain for the frozen final evaluation.

### Recorded local results

- Full suite after the final code changes: **49 passed in 20.00 seconds**.
- `python -m pip check`: **No broken requirements found**.
- `git diff --check`: passed.
- Native simulator smoke: Basic and Predict Position, each with fresh `single`
  and `history` runs at 32 decisions (rollout 16, minibatch 8, one PPO epoch),
  two development evaluation episodes per checkpoint, both plotting commands,
  then single-frame resume to 48 decisions. All completed. Smoke artifacts are
  temporary at `/tmp/doom-fixed-smoke-cwvh_8zd`; they are not report experiments.
- Regression coverage uses synthetic final-split seeds only; the simulator smoke
  used development seeds 1000–1001 and did not consume held-out final evaluation.

These results describe the local working-tree fixes, not a published commit.
Full matched training experiments, GPU training smoke on Tam's terminal, PACE ICE
validation, and independent teammate review remain next steps.

Folder relocation note: the shared bundle is now `results/experiments/rahul_predict_seed0/`; the recovery command above uses its current location.
