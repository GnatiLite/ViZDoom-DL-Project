# Shared protocol and interfaces

**Platform-independent instructions:** choose WSL/Linux, macOS, or native
Windows based on your machine, then choose a validated CPU or CUDA device.
Platform choice is independent of the assigned training seed. Keep the same
validated platform/device for all four conditions within one training seed.
See [platform setup](reproduction.md#11-wsl-macos-and-native-windows).


**Frozen November 30, 2026 by Tam's explicit authorization.** No further team
approval is required. The authoritative record is
[`configs/final_protocol.json`](../configs/final_protocol.json), with training
settings in [`train_predict_final.json`](../configs/train_predict_final.json).
Basic remains the pipeline check; Predict Position is the main experiment.
Training seeds are Tam=0, Caleb=1, Rahul=2. Use the platform selection and validation steps in the reproduction guide. See [final execution](#frozen-final-study-november-30).

## Public interface

```python
from src.env import make_env

env = make_env("configs/predict_position.json", condition="single")
try:
    obs, info = env.reset(seed=0)
    next_obs, reward, terminated, truncated, info = env.step(0)
finally:
    env.close()
```

| Item | Contract |
|---|---|
| `obs` / `next_obs` | `numpy.uint8`, range 0–255, CHW; copies safe for buffer storage |
| `single` (B1) | `(1,84,84)`, current frame |
| `history` (M1) | `(4,84,84)`, oldest to newest |
| `repeated` (A1) | `(4,84,84)`, four copies of current frame |
| `shuffled` (A2) | `(4,84,84)`, older three randomly permuted; current stays last |
| `action` | Integer in `env.action_space`, no-op plus one-button actions |
| `reward` | Sum of raw engine rewards during the action repeat; no clipping/normalization |
| `terminated` | Natural game completion/death; stop value bootstrap |
| `truncated` | External tick cap while game remains active; final image is valid |
| `info` | Diagnostic metrics, never concatenate into policy observation |

Images are RGB24 at 320×240, converted using Pillow `L`, then bilinear-resized to
84×84, without cropping. HUD is disabled. Other rendering settings inherit the
packaged scenario configuration, whose hash is recorded. Pixel normalization
belongs at the model boundary and must occur exactly once.

On reset, all four history slots contain the first frame. Each agent decision
appends one frame after up to four tics. Normally a four-frame stack spans 12 tics.
Every environment owns its stack. The shuffle RNG is independent from policy RNG;
explicit reset seeds derive its stream from `[shuffle_seed, episode_seed]`.
`reset(seed=None)` continues RNG streams. Stored observations must not be
reshuffled during PPO minibatch updates.

## Actions and episode endings

| Scenario | Index-to-action mapping |
|---|---|
| Basic | 0 no-op, 1 move left, 2 move right, 3 attack |
| Predict Position | 0 no-op, 1 turn left, 2 turn right, 3 attack |
| Take Cover | 0 no-op, 1 move left, 2 move right |

These are deliberate restricted discrete action sets, not all simultaneous button
combinations. Reuse the exact mapping for B0/B1/M1/A1/A2.

Native engine timeout is disabled. External caps are 300 post-reset tics for
Basic/Predict Position and 2100 for Take Cover. Initial weapon-ready tics are
excluded. These are our protocol choices, **not an exact reproduction of native
scenario timeout behavior**. These choices are frozen for the final comparison.

ViZDoom may reset its clock when a map is completed. Each action repeat therefore
executes one-tic engine calls with the same held action until completion or the
repeat limit, summing rewards and counting actual calls. `info['ticks']` can be less
than four at the last transition. `episode_ticks` excludes initial startup delay.

No automatic reset occurs. After `terminated or truncated`, call `reset()` yourself
unless your vector-environment library does so. Natural terminal states may have
no image; the returned observation then repeats the last valid image and
`final_observation_valid` is false. **Never bootstrap such a terminal observation.**
Truncations always retain a real next image; no new episode image is substituted.

For an ordinary transition or external truncation:

```text
TD residual = reward + gamma * (not terminated) * V(next_obs) - V(obs)
GAE recursion multiplier = gamma * lambda * (not (terminated or truncated))
```

Thus an external cutoff bootstraps from its own final observation but stops the
advantage recursion before the next episode. A vector library may return reset
observations and move final observations into `info`; verify its conventions at
integration time. A trainer may equivalently add the timeout bootstrap to reward,
but must not apply it twice. If the team models a time horizon as part of the task
instead, revise both environment semantics and the experiment documentation.

## Configuration and runtime diagnostics

`make_env()` accepts a JSON config path or an `EnvConfig` instance. Relative paths
are resolved from the working directory, so run commands from the repository root.
The schema rejects unknown keys; omitted keys use the defaults below.

| JSON key | Default | Accepted values / meaning |
|---|---|---|
| `scenario` | `basic` | `basic`, `predict_position`, or `take_cover` |
| `action_repeat` | `4` | Positive integer; maximum simulator tics per policy decision |
| `max_episode_ticks` | `300` | Positive integer; external post-reset tic cap |
| `image_size` | `84` | Positive integer; square image side length |

`configs/take_cover.json` explicitly sets the cap to 2100. Selecting Take Cover
in a partial config does not automatically change the default cap. The study's
current image-size convention is 84; changes require matching all conditions.
Buttons, no-op mapping, raw reward behavior, grayscale conversion, HUD policy,
and interpolation are implemented in `src/env.py`, not configurable JSON fields.
Adding a scenario or changing these rules requires a code change and validation.

`condition` and `shuffle_seed` are factory arguments, not JSON keys. The factory
**defaults to `single`**, whereas the B0 collector **defaults to `history`**.
Pass the condition explicitly in experiment scripts.

`info` contains the following diagnostics (not model inputs):

| Field | Meaning |
|---|---|
| `episode_ticks` | Actual post-reset tics accumulated so far |
| `episode_decisions` | Number of `step()` calls in the episode |
| `episode_return` | Accumulated raw reward |
| `health`, `kills` | Privileged simulator metrics for diagnostics |
| `ticks` | Tics advanced by the current decision; step output only |
| `engine_total_reward` | Engine reward total for accounting checks; step output only |
| `final_observation_valid` | Whether the engine supplied the returned step image |
| `end_reason` | `ongoing`, `terminal`, or `time_limit`; step output only |

The adapter reports `terminal` for both death and goal/map completion. Do not
interpret every terminal as a success; use the scenario-specific metric. Reset
info does not contain the step-only fields. `render_mode="rgb_array"` allows
`env.render()` to return the last raw RGB image for inspection; a natural terminal
may retain the previous image. This adapter has no interactive `human` render mode.

## Data and artifact schema

The dataset for PPO is **fresh simulator experience generated by the current
policy**. The random samples below are diagnostic artifacts, not an offline PPO
training set. No manually labeled dataset is required.

Each collector run produces:

| File | Contents and intended use |
|---|---|
| `episodes.csv` | One row per completed episode; raw data for B0 statistics |
| `summary.json` | Mean return, episode sample SD, min/max, lengths, outcome counts, collection speed |
| `manifest.json` | Status/error, config, seeds, versions, source/scenario hashes, Git state, machine metadata, UTC timestamps |
| `sample_transitions.npz` | Up to 32 transitions from episode 1 only, including actual input/next input, action/reward/flags/tics |
| `observation_channels.png` | Last valid sampled input shown channel by channel |
| `preview.gif` | Bounded prefix of the first episode; playback timing approximate |

The artifact list describes successful runs with sampling enabled. With
`--sample-steps 0`, no NPZ, channel panel, or GIF is written. With positive sampling,
the panel/GIF still requires a valid sampled next frame. A failed run may contain
only a manifest, partial CSV, and a panel written before failure; a missing summary
is not a zero score. Check `manifest.json` status before including a run in analysis.
The collector records failures occurring inside its collection block; invalid
arguments/configs or an existing output directory fail before a run is created.

To inspect a saved sample without extra dependencies, from the repository root:

```python
import numpy as np

with np.load("results/env_setup/basic_random_dev_v2/sample_transitions.npz") as data:
    print(data.files)
    print(data["observations"].shape, data["observations"].dtype)
    print(data["actions"][:5], data["rewards"][:5])
```

`episodes.csv` fields:

```text
run_id, condition, training_seed, checkpoint_decisions, eval_split,
eval_episode_seed, policy_rng_seed, episode_return, episode_decisions,
episode_ticks, terminated, truncated, wall_seconds, kills, health,
success, end_reason
```

B0 training seed/checkpoint are empty (not applicable). `condition` describes input
construction; the manifest identifies the policy as random. Success means
`kills > 0` only for Basic/Predict Position. Take Cover has no generic success flag;
report survival tics/return. `kills` and `health` are diagnostic privileged values.

NPZ fields:

```text
observations: uint8 [T,C,84,84]
next_observations: uint8 [T,C,84,84]
actions: integer [T]
rewards: floating point [T]
terminated, truncated, final_observation_valid: bool [T]
ticks: integer [T]
```

The saved prefix may end in the middle of an episode; use its flags, not array
length, to infer an episode ending. During training, the PPO owner must additionally
store **old action log-probability, value prediction, return target, and advantage**.
Those quantities are not fabricated for B0. Keep the actual shuffled observation
that was used to choose the action.


## Model, PPO and evaluation

`ActorCritic` uses Conv(32,8×8,stride4), Conv(64,4×4,stride2),
Conv(64,3×3,stride1), FC512 and categorical-policy/value heads. Inputs must be
84×84. The model converts uint8 to float and divides by 255 exactly once.
The trainer is custom PyTorch PPO, with one environment and fresh on-policy
rollouts; existing CSVs/NPZ files are not its training dataset.

`configs/train_predict_position.json` is the main-scenario config. Defaults:
rollout 256, four epochs, minibatch 64, learning rate 3e-4, gamma .99, GAE lambda
.95, policy clip .2, value coefficient .5, entropy coefficient .01, gradient norm
limit .5, per-rollout advantage normalization. Value loss is unclipped MSE.
Periodic checkpoints are saved after at least 50,000 further decisions; rollout
rounding produces 50,176 and 100,352 in the 102,400-decision pilot.

Training seeds 0/1/2 are intended independent model replications. Development
seeds 1000–1019 may be repeatedly inspected; final seeds 2000–2049 stay reserved
for the frozen final evaluation only. B0 policy RNG uses 4000+episode index; history shuffle RNG
uses 3000. These seed sets have different roles.

Evaluation uses deterministic argmax. Basic/Predict Position success is
`kills > 0`, not merely `terminated=True`; Take Cover reports survival/reward.
Average episode returns per trained model first, then report mean/sample SD
across training seeds. Episode SD is not uncertainty across trained models.
Use final checkpoints at matching actual budgets. One checkpoint is a point;
two evaluated checkpoints make a sparse curve, not proof of convergence.

## Checkpoints, logs and resume

Use `src.checkpoints.load_checkpoint()` (restricted weights-only loading with
legacy NumPy scalar support). New checkpoints use schema version 2 and contain
model/optimizer states, channels/action count, condition, seed, resolved PPO/env
configs, cumulative decisions/episodes/updates, elapsed time, action labels/vectors,
package versions and Git revision. Evaluator and resumed trainer verify saved
action meanings. Legacy checkpoints lack this mapping and cannot retrospectively
prove it. PyTorch >=2.6 is required by the supported loader path.

`training_episodes.csv` stores exact episode-ending decisions in new runs;
`elapsed_seconds` is the collection-completion time for that rollout, not exact
episode-end wall time. Legacy logs use coarse rollout-ending decisions.
`training_updates.csv` stores cumulative update IDs and finite PPO statistics.
`summary.json` includes cumulative counts, measured cumulative wall time and
session counts/time. `decisions_per_second` uses this session's decisions/time.

Resume uses saved configs, even if the original config file is deleted or has a
Windows-only path. Target budget is cumulative and must exceed saved decisions.
In-place resume requires matching log endpoints; recovering an older checkpoint
needs a new output directory. Original log rows are not rewritten. Forked logs
contain only new work with cumulative counters. Previous in-place manifest
provenance is retained under `previous_manifest`.

Resume restores model/optimizer state, **not the exact trajectory**: environment,
unfinished episode and random streams restart. Legacy checkpoints infer update
count from decisions/rollout length and use available pre-checkpoint episode time
as a lower bound, otherwise zero. Their historical full runtime is unknown.
Use fresh matched runs for the final comparison; do not silently mix resumed and
uninterrupted protocols.


## Environment and reproducibility report draft

We use Basic for pipeline checks and Predict Position for the main comparison.
Images are captured at 320×240 RGB, converted to grayscale, and resized to 84×84
with bilinear interpolation. The HUD is disabled. Observations are stored as
uint8 channel-first arrays and normalized once inside the CNN. Single uses the
current image; history uses four frames ordered from oldest to newest; repeated
copies the current frame four times; shuffled permutes the older three frames
while keeping the newest last. Every reset fills the history with the initial
observation, and each environment maintains an independent buffer.

Predict Position exposes no-op, turn left, turn right, and attack. Each decision
holds its action for up to four simulator ticks, with an external cap of 300
post-reset ticks. Rewards are accumulated from the simulator. Natural termination
and time-limit truncation are recorded separately for correct value bootstrapping.

Reproducibility records include checkpoint hashes, resolved configurations,
scenario/source hashes, software versions, device, and evaluation seeds. Repeated
WSL evaluation can establish local repeatability but cannot establish equivalence
to Windows. The original cross-platform score discrepancy remains a limitation
until matching traces explain it or the team validates a common execution
runtime. The new work split assigns Tam seed 0, Caleb seed 1, and Rahul seed 2;
seed ownership does not require different machines. Final settings are frozen below; earlier pilot models are excluded from the final comparison.

## Portable seeding revision (November 30)

The environment now identifies its seeding protocol as
`gymnasium-pcg64-reject-mt19937-overflow-v1`. Explicit reset seeds initialize
Gymnasium's RNG; reset(None) advances it. Candidate ViZDoom instance seeds are
rejected if their first MT19937 engine-seed draw exceeds INT_MAX, avoiding the
ViZDoom 1.3.2 unsigned-to-signed atoi discrepancy. The engine is reseeded after
initialization and before every new episode. Environment info exposes
`instance_seed` and `engine_seed`. This changes the episode mapping and must be
recorded in the frozen final protocol. See the
[validation evidence](../results/experiments/portable_seeding_20261130/README.md).
Old checkpoints can be evaluated diagnostically under the new mapping, but those
scores must be labeled as new-protocol evaluations. Use fresh final training;
resume does not automatically reject historical seeding protocols. Windows
validation of this correction remains outstanding.

## Frozen final study (November 30)

Tam authorized the tested defaults and waived further team approval. The frozen
study is twelve fresh models: four conditions × training seeds 0,1,2, each at
102,400 decisions (400 rollouts). This is a fixed study budget, not a convergence
claim. Final training has not been started by this documentation change.

| Setting | Frozen value |
|---|---|
| Scenario / conditions | Predict Position / single, history, repeated, shuffled |
| Images / actions | 84×84 grayscale / no-op, turn left, turn right, attack |
| Action repeat / episode cap | Up to 4 ticks / 300 post-reset ticks |
| Reward scale | 1.0 |
| Learning rate / entropy coefficient | 3e-4 / 0.01 |
| Rollout / minibatch / PPO epochs | 256 / 64 / 4 |
| Gamma / GAE lambda / policy clip | 0.99 / 0.95 / 0.2 |
| Value coefficient / gradient clip | 0.5 / 0.5 |
| Advantage normalization | Enabled |
| Checkpoints | Every 12,800 decisions; select final checkpoint at 102,400 |
| Final evaluation | Argmax, 50 episodes, seeds 2000–2049, shuffle_seed=3000 |
| Runtime | Recorded WSL2, Python 3.12.3, PyTorch 2.15.0+cu132, CUDA 13.2, RTX 4060 Laptop |

Package versions, scenario hashes and normalized source hashes are in the JSON
record. The source hash snapshot identifies the frozen implementation. Its observed base
Git revision is historical provenance; check out a commit containing these files
and run the preflight before training.

### Validation and accepted limitations

Corrected reset semantics passed first/repeated/reset-after-close and independent
instance checks across all four conditions. Sixty tests passed. Each condition
completed CUDA training, checkpoint reload, and development evaluation smoke checks.
Fresh seed-10 pilots at 25,600 decisions scored 3/20 for single and 0/20 for history;
random scored 2/20. Both midpoint/final scores were unchanged. These are weak,
one-seed results, not evidence of useful learning or a history advantage.
Lower lr=1e-4 and entropy=.02 remain untested and are excluded. The user selected
the tested defaults with these limitations. Final outcomes may be negative or
inconclusive. Windows/macOS validation is required under runtime revision v2.

### Execution, failures and handoff

Use fresh training for every condition/seed. Do not reuse or resume old-protocol
models. If interrupted, restart fresh at the same seed and budget; retain and
report failed runs. Never selectively reseed, extend budgets for a favored model,
or tune using final episodes. Intermediate checkpoints support development curves,
not final-set checkpoint selection.

Run from the repository root using the frozen source/runtime. Replace CONDITION
with single/history/repeated/shuffled, SEED with the assigned 0/1/2, and DEVICE
with your validated cpu or cuda device:

```bash
python -m src.train --config configs/train_predict_final.json --condition CONDITION --seed SEED --budget 102400 --device DEVICE --output results/local/final_seedSEED_CONDITION
python -m src.evaluate --checkpoint results/local/final_seedSEED_CONDITION/checkpoint_final.pt --split final --device DEVICE --output results/local/final_seedSEED_CONDITION_eval
```

Each owner delivers four checkpoints separately from Git, resolved configs,
training logs/manifests, evaluation CSVs/summaries/manifests, runtime metadata and
source identity to Rahul. Ownership does not require separate machines.

### Evaluation and reporting

Use identical final episode seeds and argmax for every trained model. Baselines
must use the same runtime and episode mapping; record random-policy RNG seeds or
fixed actions. Sampled-policy diagnostics are separate from primary results.
Report each model's mean return and success rate, then mean/sample SD across the
three training seeds and each individual seed. Compare H1 history−single, H2
history−repeated, H3 history−shuffled within matched training seed IDs. Episode SD
is not across-training-seed uncertainty. Include weak or negative results and
small-sample limitations. Any later settings/runtime change creates a new protocol
version and a new matched experiment; do not silently mix versions.
