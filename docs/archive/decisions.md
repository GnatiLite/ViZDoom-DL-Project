# Environment decision record

> Archived record. This file preserves earlier statements, including superseded status. Use [current status](../status.md), [protocol](../protocol.md), and [reproduction](../reproduction.md) for current guidance.

Status: **Basic agreed for the initial pipeline; Predict Position agreed for the main experiment**. Other protocol choices still require final team freeze.
Prepared November 1, 2026 (ET). Source requirements: proposal pp. 2–3 and
`plan.md` sections 4, 6, and 7. The original plan is preserved.

## Implemented defaults

| Decision | Choice | Rationale / limitation |
|---|---|---|
| Smoke-test scenario | Basic | Small installation/control check; not evidence that history helps |
| Main study | Predict Position (`configs/predict_position.json`) | Team agreement reported by Tam; Take Cover remains an optional exploratory scenario |
| Interface | Custom Gymnasium adapter over native `DoomGame` | Explicit action mapping, raw rewards, final-image and tic accounting |
| Controls | No-op plus exactly one available button | Small categorical policy; same action list for every condition |
| Observation | 320×240 RGB24 → Pillow grayscale L → bilinear 84×84 | Explicit conversion; full frame, no crop; may lose small targets |
| HUD | Disabled | Consistent visual input; diagnostic state stays outside policy input |
| Pixel storage | uint8 CHW | Compact storage; normalize only at model input |
| Conditions | single/history/repeated/shuffled | Four channels for M1/A1/A2; current frame always last |
| Reset padding | Repeat first frame four times | No history from another episode/worker |
| Action repeat | Four tics, stopping early at end/cap | Equal action frequency across conditions |
| Tic accounting | Repeated one-tic calls holding the same action | Native clock resets on successful map transitions; counter subtraction is unreliable |
| Reward | Raw scenario rewards; no additional shaping | Preserve native reward accounting; cap changes exposure duration |
| Native timeout | Disabled explicitly | Allows a genuine final observation on external truncation |
| External episode caps | Basic 300, Predict Position 300, Take Cover 2100 post-reset tics | Deliberate protocol override; excludes scenario startup delay |
| Natural endings | `terminated=True` | No bootstrap; last image can be unavailable |
| Cap ending | `truncated=True` if no natural ending | Bootstrap real final state; stop GAE across reset |
| B0 policy | Uniform over the exact discrete action list | Includes no-op; not uniform over every binary combination |
| Development episodes | 1000–1019 | Fixed development list, repeatedly inspected |
| Final episodes | 2000–2049 reserved | Collector intentionally exposes development collection only |
| B0 policy seeds | 4000 + episode index | Independent NumPy generator; stored per episode |
| Shuffle seed | 3000 combined with explicit episode seed | Independent reproducible input permutation stream |
| Parallelism | Single environment process | Validate correct behavior before optimizing throughput |

The caps above differ from the native `.cfg` timeout convention, particularly
because native episodes can begin after weapon-ready tics. Do not describe these
runs as unmodified default benchmark scores. Configuration hashes and overridden
settings are recorded in each run manifest. Compare conditions only under the
same protocol. If the team changes a cap, preprocessing, controls, assets, or
rewards, label previous runs separately and regenerate comparable evidence.

## Scenario/reward context

The official scenario page describes Basic as a target-shooting task, Predict
Position as intercepting a moving target with a rocket, and Take Cover as dodging
projectiles. Basic includes a kill reward and shooting/living penalties;
Predict Position rewards kills with a small living penalty; Take Cover rewards
survival. These descriptions motivate the candidate choice, but do not establish
which will train fastest or benefit from frame stacking.

Sources: [default scenarios](https://vizdoom.farama.org/environments/default/),
[native API](https://vizdoom.farama.org/api/python/doom_game/), and the packaged
`.cfg`/`.wad` hashes recorded with the installed ViZDoom 1.3.2 runs. Rewards may
come from both configuration and map scripts, so the adapter checks accumulated
step reward against the engine total during every B0 episode.

## Evidence and unresolved decisions

All three scenarios have 20 completed random development episodes with variable
returns. Predict Position produced 3/20 hits, which establishes reachable rewards
under this pilot, not a sufficient PPO learning rate. See `validation.md`.

- [x] Agree on Basic for the initial pipeline and Predict Position for the main experiment (reported by Tam).
- [ ] Review whether 84×84 grayscale retains sufficient target/projectile detail.
- [ ] Freeze caps and restricted actions with the training/evaluation owners.
- [ ] Confirm course policy on third-party PPO implementations.
- [ ] Record training library, hardware, budget, and complete-loop throughput.
- [ ] Confirm learned-policy deterministic evaluation/checkpoint-selection rule.
- [ ] Confirm any deadline extension; supplied PDF says November 4, 11:59 p.m. ET.

## Training implementation decisions

| Decision | Choice | Rationale / limitation |
|---|---|---|
| PPO library | Custom PyTorch implementation | Exact architecture control (plan.md §4), no SB3 integration risk noted in handoff.md, appropriate for CS 7643 |
| CNN architecture | plan.md §4 exactly: Conv(32,8×8,s4)→Conv(64,4×4,s2)→Conv(64,3×3,s1)→FC(512)→heads | Matches proposal; verified output shapes for 84×84 input |
| Weight initialisation | Orthogonal (gain=√2 for ReLU layers, 0.01 for policy head, 1.0 for value head) | Standard PPO practice for stable early learning |
| Pixel normalisation | `obs.float() / 255.0` inside ActorCritic.forward() | Exactly once, at the model boundary; uint8 stored in rollout buffer |
| Advantage estimation | GAE per handoff.md exact semantics: bootstrap on truncation, zero on termination, stop recursion at any episode end | Preserves Tam's episode-boundary contracts |
| Rollout buffer | Single environment, T=256 decisions, numpy uint8 arrays | Start-with-one-env recommendation from handoff.md; ~7 MB per buffer |
| PPO epochs / minibatches | 4 epochs, 64-sample minibatches (256/64=4 passes per epoch) | plan.md proposed defaults; rollout_length must be divisible by minibatch_size |
| Advantage normalisation | Per-rollout normalisation enabled | plan.md recommendation; reduces variance across scenarios with different reward scales |
| Value loss | MSE (unclipped) | Simpler; clipped value loss is controversial and not specified in plan.md |
| Approximate KL | Reverse KL E[(r−1)−log r] | Always non-negative; more numerically stable than simple log-ratio |
| Shuffle seed during training | shuffle_seed=3000 (env default); first reset seeded with training_seed | Gives different shuffle stream per training_seed via [3000, training_seed] combination |
| Subsequent episode seeds | seed=None after first reset | Continues env's internal RNG stream; full trajectory reproducible from training_seed |
| Resume limitation | Environment/shuffle RNG state not restored on resume | Model and optimiser are fully restored; trajectory will diverge from continuous run |
| Log format | Two CSVs per run: training_episodes.csv, training_updates.csv | Machine-readable; Rahul uses `decisions` column as x-axis for learning curves |
| Checkpoint format | torch.save dict with model, optimiser, config, metadata | Self-contained; Rahul can reconstruct model without the original config file |

## Change log

| Date | Change | Reason / affected evidence |
|---|---|---|
| Nov 1, 2026 | Initial environment/data implementation | Implements the proposal's visual-only simulator pipeline |
| Nov 1, 2026 | Replace episode-clock subtraction with individual tic counting | First B0 run caught clock reset on goal completion; failed run retained, corrected runs use `_v2` |
| Nov 2, 2026 | Add src/model.py, src/train.py, configs/train.json | Implements Caleb's CNN/PPO training responsibilities; see training decisions table above |

Main scenario: **Predict Position (agreed)**; initial pipeline: **Basic (agreed)**. Reviewer: **pending**. Frozen revision: **pending**.

## Team protocol agreement form

Fill this in together before comparable training runs; current defaults above are
implemented choices, not evidence of agreement. A short feasibility pilot may run
before final freeze if clearly labeled as a pilot.

| Item | Agreed value / record |
|---|---|
| Main scenario and config path | Predict Position: `configs/predict_position.json`; initial pipeline: `configs/basic.json` |
| Reward components and numeric scales | Pending: verify the selected installed `.cfg` and `.wad` behavior; record raw reward and any training transformation |
| Image size, grayscale/crop/interpolation, normalization boundary | Pending; current implementation documented above |
| Exact action labels/vectors, including no-op | Pending |
| Action repeat and external episode cap | Pending |
| Training budget and paired training seed allocation | Pending; suggested Tam 0, Caleb 1, Rahul 2 |
| Development/final episode seeds and evaluation action selection | Pending |
| Checkpoint format, architecture/config metadata, log schema | Defined Nov 2: torch.save dict; schema in src/train.py docstring; implemented evaluator; see `bugfixes.md` for current verification and reproduction limits |
| Code revision and software versions | Pending |
| Tam / Caleb / Rahul review and date | Pending |

Record later changes with the reason and affected run IDs. Do not silently combine
results produced with different protocols, and do not mark this form agreed until
the team has actually reviewed it.
