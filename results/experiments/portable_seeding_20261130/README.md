# Portable seeding validation — November 30, 2026

Protocol: `gymnasium-pcg64-reject-mt19937-overflow-v1`.
Gymnasium's episode RNG proposes uint32 ViZDoom instance seeds. Candidates are
rejected if their first MT19937 output exceeds INT_MAX. The RNG is reseeded by
explicit reset seeds and advances on reset(None). After initialization, ViZDoom
is always reseeded immediately before new_episode, eliminating the extra-draw
first-reset mismatch. Initialization uses a known safe bootstrap seed (1001).
This targets the verified ViZDoom 1.3.2 RNG implementation and recorded NumPy
version; it must be revalidated when upgrading the simulator or RNG implementation.

The mapping is deterministic but is not claimed globally collision-free. All 20
development seeds map to distinct engine seeds within signed int32 range; see
development_seed_mapping.json. This avoids clamping distinct seeds to INT_MAX.
Actual instance/engine seeds are exposed in environment info, and the protocol
identifier is saved in environment descriptions/manifests/checkpoints.

## Results

- All 60 tests passed (22.53 s), including first reset, repeated reset, close/reinit,
  independent instances, four observation conditions, and reset(None) progression.
- The reset probe matches on first/second/third reset and across fresh instances
  for every condition; see reset_probe.json.
- Original disputed single/history checkpoints were each evaluated twice on CUDA.
  Each run: 3/20 successes, mean return 0.0938. Episode outputs match between repeats.
- These are NEW evaluation initial states. Scores cannot be compared to old 1/20
  or Windows 10/20 as a learning improvement. No models were trained for this score.
- Windows has not yet validated this corrected implementation. Rahul should run
  the same reset probe and trace command on this updated code before claiming
  Windows/WSL equivalence. Prior Windows trace source hashes will differ by design.

Rahul's recorded PPO settings match the shared settings: lr 3e-4, entropy .01,
rollout 256, epochs 4, minibatch 64, gamma .99, lambda .95, clip .2, value .5,
gradient clip .5. His checkpoint interval is 10,000 rather than 50,000 and his
comparison used 10,240 rather than 102,400 decisions. His Windows 50% result does
not establish superior training settings: it was confounded by collapsed engine
seeds. Keep the common defaults for a corrected development baseline before
considering lower learning rate or increased entropy. Reward scale remains 1.0.

Fresh final training is recommended after protocol freeze; do not silently resume
old training across this environment change or reuse historical evaluations as if
they used the new episode mapping. Final seeds 2000–2049 remain reserved.

Four additional CUDA training smoke runs (256 decisions each, seed 0) completed
for single/history/repeated/shuffled. All checkpoints reload, produce finite
inference, and contain the new protocol identifier. See training_smoke.json;
these one-update runs validate execution, not learning quality.
