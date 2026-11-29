# Seed-0 Predict Position evidence

Compact evidence for the 102,400-decision CUDA pilot and 50,176-decision audit.
Single/history final mean returns: -0.00835 / -0.00825; both 1/20 dev successes.
Intermediate outcomes match final outcomes per condition. This is one training
seed and 20 shared development episodes, not a completed final experiment.

| Files | Purpose |
|---|---|
| `train_single/`, `train_history/` | Complete episode/update CSVs, original training manifests and summaries |
| `eval_*_mid/`, `eval_*_final/` | Raw dev episode rows, original evaluation manifests and summaries |
| `traces/` | Per-decision actions/probabilities/entropy and per-episode sequences |
| `audit.json` | Intermediate/final summary and checkpoint hash records |
| `bundle_manifest.json` | Copy locations, SHA-256 integrity inventory, current source snapshot |
| `environment_snapshot.json` | Packaging-time installed package versions; not a portable dependency lock |

See [reproduction commands](../../../docs/reproduction.md#4-regenerate-saved-figures-without-checkpoints)
and [analysis](../../../docs/status.md#seed-0-pilot-and-audit).
Checkpoints, GIFs and regenerated plots are excluded. Obtain original weights
separately for inference; this bundle alone reproduces plots/metrics. No download
location has been provided. Check weight hashes against `bundle_manifest.json`.

Copies preserve original manifests unchanged, including local absolute paths and
Git status. Do not recreate those paths. Use the bundle paths in the guide.
The training used uncommitted fixes; collected source hashes identify packaging
code, not a retroactively verified training revision. Runtime/build/OS differences
may change simulator results. Original local data was not moved or modified.

The corresponding final-checkpoint report figures are in
[results/milestone/tam_predict_seed0](../../milestone/tam_predict_seed0/).
See the [report index](../../milestone/README.md) for regeneration commands.
