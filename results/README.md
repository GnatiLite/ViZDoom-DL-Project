# Experiment artifacts

Use this index to distinguish source evidence, selected report figures and local
working files. Commands live in the [reproduction guide](../docs/reproduction.md).

| Directory | Contents and Git treatment |
|---|---|
| [final_training/](final_training/README.md) | Twelve completed final models: tracked metrics/manifests and aggregate tables; weights ignored |
| `env_setup/` | Tracked original B0/environment evidence and run registry |
| [experiments/rahul_predict_seed0/](experiments/rahul_predict_seed0/README.md) | 10,240-decision Windows comparison: commit CSV/JSON/TXT evidence; weights and download sidecars stay ignored |
| [experiments/tam_predict_seed0/](experiments/tam_predict_seed0/README.md) | 102,400-decision WSL pilot: curated metrics, manifests, package inventory and action traces for Git |
| [milestone/](milestone/README.md) | Selected report figures, captions and summaries, separated by experiment; intended for Git |
| `local/` | Ignored checkpoints, evaluations, diagnostic GIFs and scratch plots |
| `comparison_share_*/` | Ignored incoming downloads before curation |

Historical path changes:

- `comparison_share_01/` → `experiments/rahul_predict_seed0/`.
- `milestone/predict_position_seed0/` → `milestone/rahul_predict_seed0/`.

Original manifests preserve execution-time absolute paths, source hashes and Git
state; do not edit them to match the new layout. Use the inventories above to find
current files. Keep the original failed `basic_random_dev` record; corrected B0
evidence uses `_v2` folders.

PPO generates fresh simulator experience. These saved CSVs and random samples
support analysis/reporting; they are not an offline training dataset. Experiment
results and the diagnosed Windows/WSL seeding discrepancy are summarized in
[current status](../docs/status.md). Do not force-add ignored artifacts.
