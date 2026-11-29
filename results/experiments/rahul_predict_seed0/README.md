# Rahul’s Predict Position milestone experiment

This is the original shared seed-0 experiment bundle, formerly
`results/comparison_share_01/`, then `results/rahul_predict_seed0/`.
It now lives beside the other experiment under `results/experiments/`.
Original data, manifests and checkpoint contents are preserved.

## Setup and checkpoint selection

- Scenario: Predict Position; raw rewards, 84×84 grayscale, action repeat 4,
  external cap 300 ticks, no-op/turn-left/turn-right/attack.
- Conditions: single frame and four-frame chronological history; training seed 0.
- Compared budget: **10,240 decisions per checkpoint**, 40 PPO updates.
- Runtime: Windows 11, CUDA, PyTorch **2.11.0+cu128**, ViZDoom 1.3.2.
- PPO: rollout 256, four epochs, minibatch 64, learning rate 3e-4, gamma .99,
  GAE lambda .95, clip .2, value coefficient .5, entropy coefficient .01,
  gradient norm .5, checkpoint interval 10,000.
- Evaluation: deterministic argmax, 20 development seeds 1000–1019.

The single-frame job requested 100,096 decisions but was interrupted with
`KeyboardInterrupt`; its last logged update is 15,872. Its manifest correctly
remains `failed`. The milestone reused the valid **10,240-decision periodic
checkpoint**, not the interrupted job’s final state. History was trained fresh
for 10,240 decisions and completed. This was not resumed training. Restrict
single-frame training curves to the matched checkpoint budget when reporting.

## Saved Windows results versus WSL replay

| Evaluation | Condition | Decisions | Mean return | Success |
|---|---|---:|---:|---:|
| Original Windows | Single | 10,240 | 0.4465 | 10/20 (50%) |
| Original Windows | History | 10,240 | 0.4465 | 10/20 (50%) |
| WSL replay (CPU and CUDA) | Single | 10,240 | -0.00805 | 1/20 (5%) |
| WSL replay (CPU and CUDA) | History | 10,240 | -0.00805 | 1/20 (5%) |

The original Windows episode-return sample SD is 0.5186321 and mean episode
length is 53.5 ticks for both conditions. Matching results do not mean the
checkpoint weights are identical. The cross-platform discrepancy remains
unresolved; CPU versus CUDA alone did not explain it. Original `eval_*` data
belongs to Windows; do not replace it with the WSL replay or pool these scores.
The local CUDA replay artifacts are `results/local/rahul_single_cuda_01/` and
`results/local/rahul_history_cuda_01/`; those are ignored and not part of this bundle.

This experiment is distinct from the 102,400-decision WSL pilot. Both use training
seed 0, so they do not provide two independent training seeds for a matched final
comparison. Different budgets/runtime/revisions also prevent a controlled direct
comparison. No history advantage or convergence follows from these results.

## Files and sharing

| Path | Contents |
|---|---|
| `single/` | Interrupted baseline’s full training logs and manifest; selected `checkpoint_00010240.pt` |
| `history/` | Completed matched history logs and manifest; `checkpoint_final.pt` |
| `eval_single/`, `eval_history/` | Original Windows episode CSVs, summaries and evaluation provenance |
| `env_config.json`, `train_config.json` | Recorded milestone configuration; original Windows paths retained |
| `milestone_manifest.json` | Matched-budget workflow provenance and baseline SHA-256 |
| `current_code_revision.txt` | Shared code-revision note; not a substitute for each run’s provenance |

Commit this README and the small CSV/JSON/TXT evidence. Model weights (`*.pt`)
and Windows `:Zone.Identifier` sidecars are ignored and must be shared separately.
A clone without the weights can regenerate figures; it cannot replay inference
until the checkpoints are supplied. Verify checkpoint SHA-256 against the
corresponding evaluation manifest. Do not edit original paths inside manifests.
The saved training config contains a Windows-only path; use checkpoint-resolved
configs for inference or the portable repository config for new training.

## Reproduction

Use the [saved-report commands](../../../docs/reproduction.md#4-regenerate-saved-figures-without-checkpoints)
to regenerate the four figures from CSVs without model weights. The original
outputs are preserved in [the milestone folder](../../milestone/rahul_predict_seed0/).
Updated captions may differ; the saved episode metrics should match.

To evaluate the supplied weights on another runtime, follow
[checkpoint sharing and replay](../../../docs/reproduction.md#7-share-checkpoints-separately-for-inference-replay).
Write a new output directory and preserve the Windows evaluation. Its 50% success
rate is not promised on another machine. See [current status](../../../docs/status.md).
