# Run all three hypothesis comparisons

This workflow extends the short single/history comparison to include the two
controls already implemented by `VisualHistory`. It does not modify PPO,
preprocessing, or the deferred training resume/logging behaviour.

| Hypothesis | Primary return difference | Intervention |
|---|---|---|
| H1 | history minus single | Four chronological frames versus one current frame |
| H2 | history minus repeated | Four distinct chronological frames versus four copies of the current frame |
| H3 | history minus shuffled | Chronological order versus shuffled older three frames, newest frame fixed last |

Repeated/shuffled policies are trained from scratch under their respective inputs.
The same wrappers are used during evaluation; these are not test-time-only swaps.
All four-channel conditions have the same architecture and parameter count.

## Continue from Rahul's current checkpoints

Run from the repository root in VS Code PowerShell:

```powershell
cd C:\Users\Rahul\Deep-Learning-Project
git pull --ff-only origin rahul-evaluation
.\.venv\Scripts\python.exe -m src.run_hypotheses --baseline results/local/predict_full_01/train_single_s0/checkpoint_00010240.pt --history results/local/predict_milestone_01/train_history/checkpoint_final.pt --output results/local/predict_hypotheses_01 --device cuda
```

The runner checks all supplied checkpoints before starting training. It reuses
single/history, then trains repeated/shuffled to **10,240 decisions at seed 0**,
using the baseline checkpoint's saved environment and PPO settings. A resolved
copy of the environment config avoids rereading a changed scenario JSON. Budget,
seed, action count, channel count, environment config, and PPO settings must match.
Only the input condition changes. Existing checkpoint files remain untouched.

The two new runs take approximately 17–20 minutes at the previously measured
18–22 decisions/second, plus startup, evaluation, and plotting. This is an estimate.
The workflow evaluates all four models again using the current common evaluator,
deterministic argmax actions, and development episode seeds 1000–1019. It does
not consume reserved final seeds. No additional training seeds are launched.
The common evaluation protocol is checked before plotting/aggregation.

A new output directory is required. New runs, raw evaluations, checkpoint hashes,
resolved configs, report notes, and progress/failure status are saved together.
If interrupted, keep the directory and send the error. Completed control
checkpoints can be reused via `--repeated PATH` and `--shuffled PATH` in a new
output directory; this does not resume incomplete training. Supplying `--history`
is optional: if omitted, history is trained fresh at the baseline's budget.

## Outputs

```powershell
explorer .\results\local\predict_hypotheses_01\figures
```

| File | Meaning |
|---|---|
| `seed_scores.csv` | Episode mean/SD, success and lengths for each trained checkpoint |
| `results_table.csv` | Return and outcome comparison across all supplied conditions |
| `hypothesis_differences.csv` | H1/H2/H3 model-mean differences within each seed and budget |
| `hypothesis_summary.csv` | Mean paired effect and sample SD across available training-seed pairs |
| `hypothesis_comparison_10240.png` / `.pdf` | H1/H2/H3 return differences at the matched budget |
| `checkpoint_comparison.png` / `.pdf` | All four conditions' model means at a common budget/seed set |
| `evaluation_curve.png` / `.pdf` | Actual evaluated checkpoints; one point per condition in this short workflow |

The older `paired_differences.csv` remains H1-only for backward compatibility.
Use the new hypothesis files for the complete set. `plot_results` can also
aggregate multiple training seeds when supplied compatible evaluation folders:
matching is by both training seed and actual checkpoint budget. Missing controls
or unmatched seeds/budgets do not produce fabricated hypothesis effects. Each
budget remains separate. Existing two-condition report figures are unchanged;
`plot_report` still expects only single/history.

## Interpretation and remaining scientific work

A positive paired return difference favours chronological history for that
comparison. A zero or negative result is a valid observation, not a reason to
rename or selectively exclude a run. Report all three effects, episode counts,
training seed count, budgets, and incomplete/failed experiments explicitly.

The default run gives **preliminary one-seed evidence for all three comparisons**,
not a completed multi-seed final study. With one seed, the paired training-seed SD
is blank and no across-seed error bar or significance test is produced. Repeated
successes across evaluation episodes do not substitute for independent training
seeds. Complete at least three training seeds per condition at a feasible shared
budget before the final study's stronger conclusions; reserve final evaluation
until the protocol is frozen. Matching seed IDs do not imply identical trajectories.

The CSV outcome tie in Rahul's existing H1 results remains unexplained by action
traces. These controls do not establish the cause of that tie; policy/action
inspection remains a useful independent diagnostic. No hypothesis is marked
supported automatically and no new experimental scores are claimed by adding code.

## Implementation validation

The non-native suite passed 32 tests, with seven native simulator cases excluded.
New tests verify that only missing controls are trained, all four conditions are
evaluated, reused files remain intact, incompatible budgets/configs are rejected,
failures are recorded, and H1/H2/H3 effects use matched training seeds/budgets.
The plotting test exercises all four conditions and all three output effects.
These synthetic checks are not control-policy research results. Actual GPU
control training still needs to run on the team's working machine.
