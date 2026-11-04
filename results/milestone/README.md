# Report figures by experiment

| Folder | Experiment | Evaluated checkpoint budget | Original development success |
|---|---|---:|---:|
| [rahul_predict_seed0/](rahul_predict_seed0/) | Earlier Windows/CUDA comparison | 10,240 decisions | 10/20 per condition |
| [tam_predict_seed0/](tam_predict_seed0/) | Later WSL/CUDA pilot | 102,400 decisions | 1/20 per condition |

Each folder contains the same four report figure types in PNG and PDF, captions,
evaluation summary CSV and data audit JSON. The newer folder also includes an
input-hash manifest. These are separate seed-0 experiments with different budgets
and runtimes, not independent matched replications. The Windows/WSL replay
mismatch remains unresolved; see [status](../../docs/status.md).

The original `predict_position_seed0/` folder was renamed to
`rahul_predict_seed0/`; its existing figure and metric files are unchanged.
The second folder was generated from the saved final evaluations and training
CSVs, without training or evaluating models again. Intermediate-checkpoint
comparisons remain in the experiment audit; these figures use the selected 10,240-decision checkpoints for the earlier
experiment and the final 102,400-decision checkpoints for the later pilot.

Use [the report regeneration commands](../../docs/reproduction.md#4-regenerate-saved-figures-without-checkpoints)
to rebuild either report into a new local directory from its saved evidence.
No checkpoint weights are required.

Commit these selected report artifacts and this index. Keep model weights and
scratch figures outside Git. The source data lives under `results/experiments/`.
