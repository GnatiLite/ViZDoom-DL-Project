# Environment/data handoff to training, evaluation, and report owners

> Archived record. This file preserves earlier statements, including superseded status. Use [current status](../status.md), [protocol](../protocol.md), and [reproduction](../reproduction.md) for current guidance.

> November 4 integration update: Basic is the agreed initial pipeline; Predict Position is the main experiment. See [bug fixes and reproduction status](bugfixes.md) for current fixes, verification, and unresolved cross-machine results. Earlier dated evidence below is retained as history.

## What is ready

`src.env.make_env(config, condition, shuffle_seed)` returns a Gymnasium environment.
It supports Basic, Predict Position, and Take Cover with visual-only inputs. All
four input conditions are implemented; only random policies have been evaluated.
See `validation.md` for measured evidence and `progress.md` for reviews
still needed. No PPO model, trained checkpoint, or learned-policy evaluator exists.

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
scenario timeout behavior**. Review and freeze them before comparable training.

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

## Caleb: training owner's next steps

1. ~~Check course rules on using an existing PPO implementation. Add and pin training
   dependencies to the root `requirements.txt`; record hardware/CUDA compatibility.~~
   **Done (Nov 2):** custom PyTorch PPO implemented; `torch>=2.1.0` added to
   `requirements.txt` with CPU/MPS/CUDA/PACE ICE install notes. See `decisions.md`.
2. ~~Import `make_env()` and run one complete episode. Run the existing tests.~~
   **Done (Nov 2):** `make_env()` integrated in `src/train.py`; existing tests unchanged.
3. Choose/freeze the main scenario with the environment owner after a short pilot.
   **Current:** Basic is the initial pipeline; Predict Position is the agreed main experiment. See `bugfixes.md` for smoke-test evidence and remaining work.
4. ~~Build the proposal's CNN actor/value heads or configure the approved library.
   Confirm normalization and CHW handling. Do not stack the already-stacked input.~~
   **Done (Nov 2):** `src/model.py` implements plan.md §4 architecture exactly;
   normalisation is inside `ActorCritic.forward()`; no double-stacking.
5. Start with one process, `single`, seed 0. Check finite losses and correct timeout
   bootstrapping, then save/reload and evaluate a checkpoint.
   **Current:** PyTorch is installed and local CUDA availability was confirmed by Tam. See `bugfixes.md` for tests and resume limitations.
6. Measure full PPO collection/update throughput, choose a common decision budget,
   then run `history` with matched settings. Count decisions across all workers.
7. Final B1/M1 experiments use at least seeds 0, 1, 2. A1/A2 follow after the core
   comparison. Use separate worker seeds and separate environment instances.

Checkpoint format and log schema are defined in the `src/train.py` module docstring.
SB3 was not used; the implementation is custom PyTorch (see `decisions.md`).

## Rahul: evaluation/report owner's next steps

1. Use development episode seeds 1000–1019 for pilot decisions and learning curves.
   Reserve 2000–2049 for the frozen final evaluation. IDs alone do not create new maps.
2. Evaluate learned agents with the same scenario, action set, caps, and reward.
   Choose the same action-selection convention for every learned condition.
3. For trained agents first average episode returns per trained model, then compute
   mean and sample SD across training seeds. B0 episode SD is a different quantity.
4. Use the implemented `src.evaluate`, `src.plot_results`, and `src.plot_report`; see `evaluation.md` and `bugfixes.md`.
5. Use the environment artifacts for the milestone's data pipeline and method
   implementation evidence. Do not present B0 results as evidence for H1–H3.
6. Cite the proposal's literature and document preprocessing, caps, action mapping,
   simulator version, seed counts, and actual completed training budget.

## Handoff acceptance

Complete only after another teammate installs the environment, passes the tests,
runs a random episode collection, reviews observations/actions, and acknowledges
the cutoff convention. Record their review in the progress tracker. Scenario choice is agreed; final protocol freeze and experiment replication remain open; code readiness is not a research result.

## First shared training-to-evaluation milestone

Training scripts (`src/model.py`, `src/train.py`) and the checkpoint/log schema
are now implemented. The items below track integration acceptance — code existing
is not the same as the loop having run end-to-end.

- [ ] All three record the agreed scenario, rewards, image size, actions, repeat,
  and episode cap in `docs/decisions.md`.
- [ ] Caleb runs a short `single` PPO job with a recorded seed and decision budget,
  finite losses, and training-progress logs.
- [ ] Caleb saves a checkpoint with the architecture, condition, action mapping,
  resolved environment/PPO configuration, normalization rules, seed, actual
  training decisions, code revision, and dependency versions needed to reload it.
- [ ] Rahul loads that checkpoint in a fresh process, constructs the same environment,
  and records complete development evaluation episodes using the shared seed list.
- [ ] Rahul saves raw episode returns/lengths and an evaluation summary, then produces
  a learning curve from evaluations at multiple recorded training budgets. A single
  evaluated checkpoint is one data point, not a learning curve.
- [ ] Tam checks observations, actions, reward accounting, and episode-boundary behavior
  during integration, including the chosen library's timeout bootstrap handling.
- [ ] Repeat the working path with `history`, changing input construction/channels
  while keeping the agreed environment settings and budget matched.
- [ ] Freeze the reusable commands and protocol, then distribute one paired seed
  per teammate as described in `progress.md`.

The trainer and evaluator share the checkpoint loader and saved environment configuration. See `bugfixes.md` for schema additions, resume commands, and verification. The shared evaluator needs
model loading and policy inference; `src.collect_random` does not provide these.
