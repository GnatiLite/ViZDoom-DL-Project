# Caleb's CNN/PPO Methods and Training Diagnostics Draft
# (For integration into ICLR template)
# Written from actual implementation; all numbers verified against src/model.py and src/train.py

---

## 3. Technical Approach (Caleb's sections)

### 3.1 Observation Preprocessing

Each ViZDoom frame is captured at 320×240 RGB24, converted to grayscale using
Pillow's luminance mode (L), and bilinear-resized to 84×84 pixels without cropping.
The HUD is disabled. Observations are stored as `uint8` arrays in channel-first
format (C, H, W) with values in [0, 255]; division by 255 occurs exactly once,
inside the network's forward pass.

The four observation conditions differ only in C:

| Label | C | Construction |
|---|---:|---|
| Single (B1) | 1 | Current frame only |
| History (M1) | 4 | Four consecutive frames, oldest to newest |
| Repeated (A1) | 4 | Four copies of the current frame |
| Shuffled (A2) | 4 | Newest frame fixed last; three older frames randomly permuted |

On episode reset all four history slots are initialized with the first frame,
preventing information leakage across episodes. Stored rollout observations are
never reshuffled during PPO optimization.

### 3.2 CNN Architecture

We implement an actor-critic network from scratch in PyTorch, following the
architecture in our proposal exactly:

| Layer | Configuration | Output shape |
|---|---|---|
| Conv1 + ReLU | 32 filters, 8×8 kernel, stride 4, no padding | N×32×20×20 |
| Conv2 + ReLU | 64 filters, 4×4 kernel, stride 2, no padding | N×64×9×9 |
| Conv3 + ReLU | 64 filters, 3×3 kernel, stride 1, no padding | N×64×7×7 |
| Flatten | — | N×3136 |
| FC + ReLU | 3136→512 | N×512 |
| Policy head | 512→num_actions | Categorical logits |
| Value head | 512→1 | Scalar state value |

The feature extractor is shared between policy and value heads. All weights are
initialized orthogonally: gain √2 for ReLU layers, 0.01 for the policy head, and
1.0 for the value head.

The only architectural difference across conditions is the number of input channels.
Single uses C=1 (1,680,549 parameters); History, Repeated, and Shuffled use C=4
(1,686,693 parameters, +6,144 in Conv1's weight matrix). All four-channel
conditions have identical architecture and parameter counts.

### 3.3 PPO Training

We implement PPO from scratch rather than via Stable-Baselines3, to control every
detail of the GAE semantics required by the environment and for course-appropriate
transparency. The implementation is in `src/train.py`.

**Rollout collection.** A single environment generates 256-step rollouts. For each
step the policy is sampled categorically; `uint8` observations, actions, rewards,
episode-end flags, and old log-probabilities are stored in numpy arrays. The final
observation of each truncated (time-limit) episode is retained as the bootstrap
target; episodes ended by death or goal completion are marked as terminated and do
not bootstrap.

**Advantage estimation.** We use Generalized Advantage Estimation (GAE) with
the exact semantics from our protocol:

```
δ_t  = r_t + γ · (1 − terminated_t) · V(next_s_t) − V(s_t)
Â_t  = δ_t + γλ · (1 − (terminated_t ∨ truncated_t)) · Â_{t+1}
```

This bootstraps value from the final frame of a time-limited episode but stops
the advantage recursion at any episode boundary. All bootstrap calls are batched
into a single forward pass.

**PPO objective.** The clipped surrogate loss is:

```
L = −E[min(r_t Â_t,  clip(r_t, 1−ε, 1+ε) Â_t)]
      + c_v · MSE(V(s_t), returns_t)
      − c_e · H(π(·|s_t))
```

where r_t = π(a_t|s_t) / π_old(a_t|s_t). Advantages are normalized per rollout
(zero mean, unit variance, with numerically stable std). The model is updated for
4 epochs over randomly shuffled 64-sample minibatches (16 total gradient steps
per rollout). Non-finite losses raise an error; gradient norms are clipped to 0.5
with `error_if_nonfinite=True`.

**Hyperparameters.**

| Setting | Value |
|---|---|
| Optimizer | Adam, lr=3×10⁻⁴ |
| Discount γ | 0.99 |
| GAE λ | 0.95 |
| PPO clip ε | 0.2 |
| Value coefficient c_v | 0.5 |
| Entropy coefficient c_e | 0.01 |
| Max gradient norm | 0.5 |
| Rollout length | 256 |
| Minibatch size | 64 |
| Epochs per rollout | 4 |

**Checkpointing and logging.** Periodic checkpoints (every 50,000 decisions) and
a final checkpoint save model weights, optimizer state, cumulative decision/episode/
update counts, the resolved environment and PPO configurations, action labels,
software versions, and a git revision. Two CSVs log per-episode returns and per-
update PPO statistics. Checkpoint loading uses a restricted pickle loader to avoid
unrestricted deserialization.

---

## 4. Training Diagnostics

### 4.1 Basic Scenario: Code Audit and Collapse Diagnosis

We ran PPO on the Basic shooting scenario (seed 1, 25,600 decisions) and
performed a detailed code audit to determine whether the collapse to 0% success
is caused by a bug or a training dynamics issue.

**Scenario solvability.** A scripted ATTACK-only agent achieves a 50% kill rate
across 10 episodes (kill reward +95, 6 tics; miss timeout −410). The scenario is
solvable. The action mapping is correct (action 3 = [0,0,1] = ATTACK).

**Code audit: no bugs found.** We verified:
- GAE correctly stops advantage recursion at episode boundaries (terminated or
  truncated); bootstrap uses V(final_obs) for truncated steps, 0 for terminal.
- Policy loss sign: `−min(r·Â, clip(r)·Â).mean()` — correct.
- Old log-probabilities captured at collection time, before any gradient update.
- Advantage normalization per rollout (before epoch loop), stable denominator.
- Multi-episode rollout boundary: values[t+1] only used for mid-episode steps.

**Three factors are associated with the collapse; one is confirmed.**

**(1) WAD miss penalty (confirmed).** Each time the shotgun fires and misses, the
WAD subtracts an extra −5 reward. This is verified per step:

```
NOOP: −4/decision (4 ticks × −1 living)
ATTACK that fires and misses: −9/decision (−4 living, −5 miss)
```

This directly makes the ATTACK action worse than NOOP in every timeout episode.
The gradient from timeout episodes pushes the policy away from ATTACK regardless
of kill-episode gradients. This is a confirmed factor.

**(2) Large loss magnitudes (observed; gradient effect not separately measured).**
With rewards ±300 and value_coef=0.5, the recorded loss magnitudes are:

| Update | Value loss | Policy loss |
|---:|---:|---:|
| 1 | 2,562 | 0.009 |
| 2 | 2,924 | 0.007 |
| 3 | 4,033 | 0.018 |

We did not separately measure per-parameter gradient magnitudes from each loss
term. The relative influence of value vs policy gradient on shared CNN features
was not directly measured.

**(3) GAE advantage propagation (expected algorithm behavior).** The GAE
recursion back-propagates the kill-step advantage to preceding steps:
- Kill step (ATTACK): Â ≈ +99
- One step before kill: Â ≈ +89 (via γλ × 99)
- Two steps before: Â ≈ +80, etc.

This is correct GAE behavior, not a defect. When NOOP happens to precede a kill
(as it does for a uniform random policy that attacks ~25% of decisions), those
NOOP steps receive positive normalized advantage. This is expected Monte Carlo
credit assignment over multi-step episodes.

**Per-update collapse timeline:**

| Update | Entropy | P(NOOP) on fixed obs | Value loss | Clip fraction |
|---:|---:|---:|---:|---:|
| 1 | 1.360 | 0.22 | 2,562 | 0.342 |
| 2 | 1.341 | 0.22 | 2,924 | 0.415 |
| 3 | 1.187 | **0.60** | 4,033 | **0.771** |
| 4 | 0.811 | 0.81 | 3,019 | 0.736 |
| 5 | 0.399 | **1.00** | **246** | 0.359 |
| 6+ | 0.000 | 1.00 | ~170 | 0.000 |

The 77% clip fraction at update 3 indicates a large policy change within that
update's four optimization epochs. At that update, P(NOOP) on the fixed
reference observation jumps from 0.22 to 0.60. We cannot determine from these
measurements alone whether the miss-penalty gradient, the loss magnitude
difference, or both primarily drove this shift. After update 5 the value loss
drops sharply (from ~3,000 to ~246), consistent with the value function quickly
fitting the now-trivial target of −300 for all states.

**Diagnostic test: reward_scale=0.01.** We added a `reward_scale` parameter
(default 1.0, backward-compatible) to TrainConfig and ran Basic with
reward_scale=0.01. We evaluated both checkpoints on 10 episodes, environment
seeds 1000–1009, action-sampling seed `torch.manual_seed(42)`. A uniform random
policy on the same seeds serves as a baseline. Sampled evaluation is diagnostic
only and is not part of the final evaluation protocol.

| Checkpoint | Greedy success | Sampled success | P(ATTACK) | Dominant greedy action |
|---|---:|---:|---:|---|
| Original (collapsed) | 0/10 (0%) | 0/10 (0%) | 0.000 | NOOP 100% |
| Scaled 0.01 | 0/10 (0%) | 7/10 (70%) | 0.092 | LEFT 56% |
| **Random baseline** | 5/10 (50%) | — | 0.25 (uniform) | — |

Reward scaling prevents entropy collapse. The sampled scaled policy (70%)
exceeds the random baseline (50%), indicating partial learning. The greedy
policy (0%) is worse than a random baseline (50%) because LEFT (36% probability)
is the argmax, not ATTACK (9% probability). These are separate failure modes:
the sampled and greedy results do not contradict each other.

At 25,600 decisions, the scaled checkpoint achieved 70% sampled success but 0%
greedy success. Whether additional training improves greedy performance remains
untested. We cannot attribute the original collapse solely to the loss magnitude
difference based on this test.

**Conclusion.** The collapse on Basic is not a code bug. Code audit confirmed
correct GAE semantics, correct loss signs, and correct old log-probability
capture. The WAD miss penalty (−5/shot) is a confirmed factor that makes ATTACK
systematically worse than NOOP in all timeout episodes. The large loss magnitudes
and GAE credit propagation are associated factors whose individual causal
contribution has not been separately measured.

Whether reward scaling should be applied to Predict Position final runs is a
team protocol decision. Basic's reward structure differs from Predict Position,
so the dynamics may not transfer directly.

### 4.2 Predict Position Training Behavior (Seed 0, Tam's Runs)

Tam ran both single and history conditions on Predict Position to 102,400 decisions
(400 rollouts, seed 0) on CUDA. The training logs are in
`results/experiments/tam_predict_seed0/`.

**Entropy collapse timeline.**

| Condition | Entropy < 0.1 at | Final entropy |
|---|---:|---:|
| Single | update 41 (~10,500 decisions) | 0.017 |
| History | update 62 (~15,900 decisions) | 0.318 |

Predict Position's smaller reward scale delays collapse significantly compared to
Basic. History maintains substantially higher entropy throughout, suggesting it
explores for longer.

**Learned strategies.** Both conditions collapsed to repetitive deterministic
sequences. Single: turn right, attack, repeat right-turns and attacks. History:
attack early, then turn/no-op sequences. Both achieved 1/20 success (kill) on 20
development episodes at the final checkpoint, with mean return −0.0084 (single)
and −0.0083 (history). The 0.0001 difference in mean return is not evidence of a
history advantage.

**Cross-machine discrepancy (unresolved).** Rahul's earlier evaluation on Windows
(PyTorch 2.11, seed 0, 10,240-decision checkpoint) reported 10/20 successes and
mean return 0.4465 for both conditions. Tam's WSL replay of the same checkpoints
gave 1/20 on both CPU and CUDA. The root cause has not been identified; it is not
explained by CPU-vs-GPU differences alone. This discrepancy must be resolved before
cross-seed results can be interpreted reliably.

### 4.3 Summary of Diagnostic Findings

| Scenario | Condition | Decisions | Success rate | Entropy collapse |
|---|---|---:|---:|---|
| Basic | Single | 25,600 | 0% | Update 6 (~1,500 decisions) |
| Predict Position | Single | 102,400 | 5% (1/20) | Update 41 (~10,500 decisions) |
| Predict Position | History | 102,400 | 5% (1/20) | Update 62 (~15,900 decisions) |

The collapse pattern is consistent with standard PPO findings: without adaptive
learning rate schedules, KL-divergence early stopping, or stronger entropy bonuses,
a single-environment PPO with these defaults may converge to degenerate policies
in environments with sparse or high-magnitude rewards. These results will be
reported as empirical findings; we do not post-hoc modify the hyperparameters to
produce better-looking curves.

---

## Gate Status for Seed-1 Final Runs (Phase 3)

The following items must be resolved by the team before launching seed-1 final runs:

| Item | Status |
|---|---|
| Code commit on a shared revision | **Blocking** — merge has been done locally but not pushed; Caleb needs to push |
| Cross-machine discrepancy resolved | **Blocking** — Rahul+Tam need to establish a validated common environment |
| Seed allocation (Tam=0, Caleb=1, Rahul=2) | **Proposal only** — not yet formally agreed |
| Training budget (102,400 decisions) | **Used in seed-0 pilot** — not formally frozen |
| Final evaluation procedure (argmax, seeds 2000–2049) | **Implemented** — not formally frozen |
| Hyperparameters unchanged from seed-0 | Required for fair comparison |

Caleb can run seed-1 training once the team confirms the first two items are resolved
and the protocol is frozen. Commands ready to run:

```bash
# Single condition, seed 1, Predict Position, 102,400 decisions
python -m src.train --config configs/train_predict_position.json \
  --condition single --seed 1 --budget 102400 \
  --output results/experiments/caleb_predict_seed1/single --device cuda

# History condition (run after single completes or in parallel if compute allows)
python -m src.train --config configs/train_predict_position.json \
  --condition history --seed 1 --budget 102400 \
  --output results/experiments/caleb_predict_seed1/history --device cuda

# Repeated and shuffled conditions
python -m src.train --config configs/train_predict_position.json \
  --condition repeated --seed 1 --budget 102400 \
  --output results/experiments/caleb_predict_seed1/repeated --device cuda

python -m src.train --config configs/train_predict_position.json \
  --condition shuffled --seed 1 --budget 102400 \
  --output results/experiments/caleb_predict_seed1/shuffled --device cuda

# Evaluation after each training run (replace CONDITION and PATH)
python -m src.evaluate \
  --checkpoint results/experiments/caleb_predict_seed1/CONDITION/checkpoint_final.pt \
  --output results/experiments/caleb_predict_seed1/eval_CONDITION_final \
  --split final --device cuda
```

Expected throughput on CUDA: ~115 decisions/second (from Tam's seed-0 runs),
so 102,400 decisions ≈ 15 minutes per condition, ~60 minutes total if sequential.
