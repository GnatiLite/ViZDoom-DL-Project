# Final training results: seeds 0, 1 and 2

All twelve training runs and final evaluations are complete and verified.
Each model trained fresh for 102,400 decisions (400 PPO updates) and was evaluated
with argmax on the same 50 episode seeds 2000–2049. This is 600 evaluation episodes
across twelve models, not 600 independent training replications. The bundle
includes all three training seeds. All supplied run manifests record
WSL/CUDA; owner assignments do not establish who physically ran each model.

## Results

| Seed | Condition | Success | Mean return |
|---|---|---:|---:|
| 0 | single | 12% | 0.06250 |
| 0 | history | 38% | 0.32222 |
| 0 | repeated | 6% | -0.00220 |
| 0 | shuffled | 8% | 0.01312 |
| 1 | single | 4% | -0.01840 |
| 1 | history | 8% | 0.00960 |
| 1 | repeated | 12% | 0.04998 |
| 1 | shuffled | 14% | 0.08340 |
| 2 | single | 18% | 0.12422 |
| 2 | history | 8% | 0.01808 |
| 2 | repeated | 4% | -0.01840 |
| 2 | shuffled | 12% | 0.05392 |

## Across-training-seed summary

| Condition | Success mean ± sample SD | Return mean ± sample SD |
|---|---:|---:|
| single | 11.33% ± 7.02 pp | 0.05611 ± 0.07152 |
| history | 18.00% ± 17.32 pp | 0.11663 ± 0.17809 |
| repeated | 7.33% ± 4.16 pp | 0.00979 ± 0.03573 |
| shuffled | 11.33% ± 3.06 pp | 0.05015 ± 0.03529 |

SD above is across three trained models, not evaluation episodes. History has the
highest average but substantial seed variability. It beats single and repeated
in two seeds, and shuffled in only one seed. Its average advantage is strongly
influenced by seed 0; evidence for a robust ordering benefit is inconclusive.
`seed_results.csv` and `aggregate_results.csv` contain the derived tables.
Final-protocol baseline evaluation and final plots/report remain separate tasks;
the development baselines are not final test-set baselines.

## Verification and folder repair

Verified all twelve complete manifests, matching configs, fresh-run status,
102,400-decision budgets, 400 finite update rows, final checkpoint SHA-256 values,
50 evaluation seeds per model, and return/success summaries recomputed from CSVs.
Training revisions 66ca92a and f4e9521 contain identical environment, wrappers,
model and trainer code, matching the inspected implementation.

Each training folder has manifest.json, summary.json and training CSVs; evaluation
folders have manifest.json, summary.json and episodes.csv. files_sha256.json hashes
the raw CSV/JSON records at packaging time (excludes itself, README, derived tables
and weights). Existing absolute paths preserve provenance. Duplicate model weights were removed from this folder after SHA-256 verification
against the originals in `results/local/final_seed*_*/`. Original checkpoints
remain there, ignored, and must be shared separately for inference; CSV/JSON records support
analysis and plots. Do not tune on final evaluation results.

See [the reproduction guide](../../docs/reproduction.md) for the workflow.
