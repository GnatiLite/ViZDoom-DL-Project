# Final training results: seeds 0 and 1

This committed bundle contains eight completed 102,400-decision training runs and
their final argmax evaluations (50 common episode seeds 2000–2049 per model).
All use corrected seeding. Seed 2 is not yet included: the copied seed-2 single
manifest was still running at packaging time. Do not interpret this as the full
three-seed study. Seed IDs identify replications, not verified operator identities.

| Training seed | Condition | Success | Mean return |
|---|---|---:|---:|
| 0 | single | 12% | 0.06250 |
| 0 | history | 38% | 0.32222 |
| 0 | repeated | 6% | -0.00220 |
| 0 | shuffled | 8% | 0.01312 |
| 1 | single | 4% | -0.01840 |
| 1 | history | 8% | 0.00960 |
| 1 | repeated | 12% | 0.04998 |
| 1 | shuffled | 14% | 0.08340 |

Each training folder contains manifest.json, summary.json, training_episodes.csv,
and training_updates.csv. Each evaluation folder contains manifest.json,
summary.json, and episodes.csv. Original paths in manifests preserve provenance;
they need not match the copied folder locations. Hardware and software details
are recorded per run. The same conditions have mixed rankings across training
seeds; defer final conclusions until seed 2 is included.

Checkpoint hashes were verified against evaluation manifests, episode rows against
summaries, and budgets/seeds/protocol identifiers checked. files_sha256.json hashes
the committed raw CSV/JSON evidence at packaging time. It excludes this README,
itself, and weights. The 79 local .pt files (~1.5 GB bundle total) are ignored and
are not uploaded to GitHub. This Git bundle supports analysis/plot regeneration;
model inference requires sharing the final checkpoint files separately. Preserve
full local checkpoints until the project is complete.

Final evaluation data must not be used to tune hyperparameters. See
[the reproduction guide](../../docs/reproduction.md) for the experiment workflow.
