# Freeze-candidate development evidence — November 30, 2026

Purpose: assess the corrected environment before approving the final protocol.
These are development runs, not any of the twelve final models. Both models were
trained fresh with seed 10, 25,600 decisions, CUDA, corrected seeding, and
`configs/train_predict_freeze_candidate.json`. PPO defaults were retained;
reward_scale is explicitly 1.0 and checkpoint interval is 12,800 decisions.

| Policy | Decisions | Success/20 | Mean return |
|---|---:|---:|---:|
| Single mid | 12,800 | 3 | 0.0938 |
| Single final | 25,600 | 3 | 0.0938 |
| History mid | 12,800 | 0 | -0.3000 |
| History final | 25,600 | 0 | -0.3000 |
| Uniform random | — | 2 | 0.0293 |
| Always attack | — | 0 | -0.3000 |
| Always no-op | — | 0 | -0.3000 |

All evaluations use corrected-protocol development seeds 1000–1019. Learned
policies use argmax; random baseline uses action RNG seeds 4000+episode index.
Fixed baselines use action indices 3 and 0 every decision, respectively, with one
environment and sequential episode resets. Raw per-episode fixed baseline records
are in fixed_baselines.json. No final seeds were used.

Each training run completed 100 updates with finite logged metrics. Final training
entropy was 0.217201 (single) and 0.888147 (history). Thus history's zero greedy
success is not evidence that its stochastic policy has zero entropy. The one-seed,
20-episode difference versus random does not establish a learning advantage.
The original seed-overflow explanation does not by itself solve weak PPO learning.

All four 256-decision smoke checkpoints completed reload and two-episode dev
evaluation with the corrected seeding identifier (smoke_eval_*). These demonstrate
execution, not learned performance. Sixty tests passed in the preceding seed-fix
validation. No PPO code was changed for these pilots.

Training took 215.90 s for single and 219.18 s for history. Linear extrapolation
puts twelve 102,400-decision jobs near 2.9 hours of training on this machine, plus
evaluation and overhead; this is an estimate, not a measured final-run duration.

## Reproduce

```bash
python -m src.train --config configs/train_predict_freeze_candidate.json --condition single --seed 10 --budget 25600 --device cuda --output results/local/pilot_single_seed10_NEW
python -m src.train --config configs/train_predict_freeze_candidate.json --condition history --seed 10 --budget 25600 --device cuda --output results/local/pilot_history_seed10_NEW
python -m src.evaluate --checkpoint results/local/pilot_single_seed10_NEW/checkpoint_final.pt --split dev --device cuda --output results/local/pilot_single_eval_NEW
python -m src.collect_random --config configs/predict_position.json --output results/local/random_dev_NEW --episodes 20 --condition single --sample-steps 0
```

Repeat evaluation for history and each checkpoint_00012800.pt. Preserve distinct
output directories. Original checkpoints remain under ignored
results/local/freeze_pilot_20261130/. Manifests contain the base Git revision and
dirty status; the approved commit is not yet recorded. Candidate normalized source
hashes and runtime builds are in configs/final_protocol.json. files_sha256.json
inventories the copied evidence at packaging time, not a retroactive training lock.

## Freeze decision

The protocol is proposed, not approved. The tested defaults are a reproducible
candidate but not a demonstrated strong learner. Lower lr=1e-4 and entropy=.02
have NOT been tested here and should not be presented as recommended proven fixes.
Before signing off, the team should either run a bounded matched development
comparison (first change only lr to 1e-4), or explicitly accept weak performance
as a limitation of the fixed-budget study. Confirm promising tuning with another
non-final pilot seed. Never select settings using reserved final episodes.
