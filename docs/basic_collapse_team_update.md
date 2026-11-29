# Basic Scenario Collapse: Diagnostic Findings and Protocol Decision Needed

**Date:** 2026-11-29  
**Author:** Caleb  
**Status:** Decision needed before applying reward_scale to Predict Position final runs

---

## What we found

A code audit of the PPO training path found no bugs. GAE semantics, loss signs,
old log-probability capture, advantage normalization, and multi-episode rollout
boundaries are all correct.

The Basic scenario (seed 1, 25,600 decisions) collapses to 100% NOOP by update
6 (~1,500 decisions). The collapsed policy earns −300 on every evaluation episode
(0% success rate). This was traced to:

**Confirmed factor: WAD miss penalty.** When the shotgun fires and misses, the
WAD subtracts an additional −5 reward. NOOP gives −4/decision (living reward
only); a firing ATTACK that misses gives −9/decision. This makes ATTACK
systematically worse than NOOP in all timeout episodes, creating anti-ATTACK
gradient that compounds over rollouts.

**Associated observations (not separately measured as causal):**
- Value loss (2,500–4,000 MSE) is orders of magnitude larger than policy loss
  (~0.009–0.018). We did not measure per-parameter gradient magnitudes, so we
  cannot confirm this ratio directly drives the collapse.
- The 77% clip fraction at update 3 indicates a large policy update at that step.
  NOOP probability jumps from 22% to 60% on the reference observation.
- GAE correctly propagates kill-step advantage to preceding steps. When NOOP
  happens to precede a kill (uniform random policy attacks ~25% of decisions),
  NOOP steps receive positive normalized advantage. This is expected algorithm
  behavior, not a defect.

---

## What we tried

We added `reward_scale` (default 1.0) to TrainConfig. With `reward_scale=0.01`:

**Evaluation setup:** 10 episodes, environment seeds 1000–1009, action-sampling
seed `torch.manual_seed(42)`. Greedy uses argmax of action probabilities;
sampled draws from the categorical distribution (diagnostic only — not the final
evaluation protocol). A uniform random policy on the same 10 seeds serves as a
baseline.

| Metric | Original (scale=1.0) | Scaled (scale=0.01) | Random baseline |
|---|---|---|---|
| Entropy collapse update | 6 (~1,500 decisions) | None in 100 updates | — |
| Final entropy | 0.000 | 1.257 | — |
| Peak clip fraction | 77% | <1% | — |
| Training kill rate | 0% | **16.3%** | — |
| Greedy eval success | 0/10 (0%) | 0/10 (0%) | 5/10 (50%) |
| Mean return (greedy) | −300.0 | −300.0 | −186.7 |
| **Sampled eval success** | 0/10 (0%) | **7/10 (70%)** | — |
| Greedy action | NOOP 100% | LEFT 56% | — |
| P(ATTACK) | 0.000 | 0.092 | 0.25 (uniform) |

Reward scaling prevents entropy collapse and maintains a non-degenerate
stochastic policy. The sampled policy (70%) exceeds the random baseline (50%),
suggesting partial learning from exploration. However, the greedy policy (0%)
is worse than a random baseline (50%). The argmax action is LEFT (36%
probability), not ATTACK (9% probability).

At 25,600 decisions, the scaled checkpoint achieved 70% sampled success but 0%
greedy success. Whether additional training improves greedy performance remains
untested.

**Key distinction:** Sampled success above the random baseline indicates the
stochastic policy has found useful structure, but the greedy policy has not
converged. These are separate failure modes — the sampled result does not imply
the policy is "almost there" for greedy evaluation.

---

## What this does NOT tell us about Predict Position

- Predict Position's reward structure is different (no confirmed −5 miss penalty).
- Predict Position already uses a smaller effective reward scale (~1 unit vs ~300
  for Basic), so the loss imbalance is less severe.
- Predict Position's collapse is slower (update 41–62) and to a different policy
  (repetitive attack/turn sequences, not pure NOOP).
- Applying reward_scale=0.01 to Predict Position would change the value targets
  and potentially slow convergence. We have not tested this.

We should not assume Basic's dynamics transfer to Predict Position.

---

## Code change made

`src/train.py`: Added `reward_scale: float = 1.0` to `TrainConfig`.
- Scales rewards stored in the rollout buffer (used for GAE and PPO value targets).
- Does NOT scale `info["episode_return"]` in logs or evaluation metrics — those
  remain in original environment units.
- Saved in `checkpoint["train_config"]["reward_scale"]` for every checkpoint.
- Three new tests in `tests/test_training.py` cover rollout scaling, checkpoint
  persistence, and legacy-checkpoint backward compatibility.
- Default=1.0 means all existing configs and checkpoints are unaffected.

This is a protocol change. It is currently not applied to any shared or
Predict Position config.

---

## Decision needed from the team

**Before applying reward_scale to Predict Position final runs, the team should
agree on:**

1. Whether to apply `reward_scale` to Predict Position at all (not obvious that
   it's needed — Predict Position's reward scale is smaller and collapse is slower).

2. If yes, what value to use and whether to test it on a short Predict Position
   pilot run first.

3. Whether to treat Basic as a validation scenario going forward. With these
   hyperparameters and 25,600 decisions, Basic does not produce a valid greedy
   policy. Using it as a "pipeline smoke test" is fine, but it should not be
   presented as a learning result.

4. Whether the cross-machine discrepancy (Rahul's 10/20 vs Tam's 1/20 on the
   same Predict Position checkpoints) must be resolved first. This is the existing
   Gate Status blocker for all final runs.

**No final seed-1 runs have been started. Gate status is unchanged.**

---

## Commands to reproduce the diagnostic

```bash
# Original run (seed 1, collapsed): already in /tmp/basic_validation_seed1/
# Scaled run (reward_scale=0.01): already in /tmp/basic_diag_scaled/

# To reproduce:
python -m src.train --config configs/train.json --condition single --seed 1 \
  --budget 25600 --output /tmp/basic_original --device cpu

cat > /tmp/train_basic_scaled.json << 'EOF'
{
  "env_config": "configs/basic.json", "rollout_length": 256, "ppo_epochs": 4,
  "minibatch_size": 64, "learning_rate": 3e-4, "gamma": 0.99, "gae_lambda": 0.95,
  "clip_epsilon": 0.2, "value_coef": 0.5, "entropy_coef": 0.01, "max_grad_norm": 0.5,
  "normalize_advantages": true, "checkpoint_interval": 50000, "reward_scale": 0.01
}
EOF
python -m src.train --config /tmp/train_basic_scaled.json --condition single --seed 1 \
  --budget 25600 --output /tmp/basic_scaled --device cpu
```
