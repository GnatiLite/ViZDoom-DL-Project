# Experiment artifacts

- `env_setup/`: preserved environment validation and random-policy development runs.
- [Run registry](env_setup/run_registry.csv): status, scenario, condition, and artifact paths.
- `local/`: ignored scratch outputs created by README commands; do not overwrite saved runs.

Read [the validation report](../docs/validation.md) for measured results and limitations.
The registry's artifact paths are relative to the repository root.

Each successful saved run contains per-episode CSV metrics, summary statistics,
a provenance manifest, a bounded NPZ sample, a channel image, and a short GIF.
`basic_random_dev` is a retained failed run; use the corrected `_v2` runs for analysis.
The collector creates a fresh run directory but does not automatically update the
registry. Add a row when promoting a new run to preserved evidence.

These artifacts are random-policy development results, not PPO checkpoints or a
static dataset for training PPO. Keep their original manifests and source hashes.

Historical manifests record paths and Git status from the original execution.
They may mention filenames from before the reorganization. Preserve those records;
use the current registry and documentation to locate artifacts.
