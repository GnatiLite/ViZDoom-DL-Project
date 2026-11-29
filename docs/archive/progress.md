# Environment and data: implementation plan and progress

> Archived record. This file preserves earlier statements, including superseded status. Use [current status](../status.md), [protocol](../protocol.md), and [reproduction](../reproduction.md) for current guidance.

> November 4 integration update: Basic is the agreed initial pipeline; Predict Position is the main experiment. See [bug fixes and reproduction status](bugfixes.md) for current fixes, verification, and unresolved cross-machine results. Earlier dated evidence below is retained as history.

Prepared November 1, 2026 (Eastern Time). Owner: Tam Le Nguyen (Tam).
Reviewer: one training/evaluation teammate, still to be named.

## Team responsibilities and shared milestones

The division of work supplied by Tam is:

| Owner | Responsibility | Current repository status |
|---|---|---|
| Tam | ViZDoom setup, scenario tests, action definitions, single/four-frame preprocessing | Implemented and locally tested; human/team review still pending |
| Caleb | CNN/PPO training, checkpoint saving, and training-progress logging | Implemented; see current integration status below |
| Rahul | Load trained models, evaluate episode rewards, and plot learning curves/results | Implemented; see current integration status below |
| All three | Agree on the protocol, run both versions with one seed each, write their sections, discuss results/conclusion | Scenarios agreed; final matched three-seed experiments pending |

The first shared milestone is **one short single-frame training run followed by
loading its checkpoint and evaluating it**. Next, repeat through the same pipeline
with four frames. Random-policy collection alone does not complete either milestone.
See the [handoff acceptance checklist](handoff.md#first-shared-training-to-evaluation-milestone).

Suggested seed allocation, **not yet agreed**: Tam = 0, Caleb = 1, Rahul = 2.
Each person runs both `single` and `history` using their assigned seed and the same
frozen configuration, revision, and training budget: six primary trained runs.
Do not independently tune each person's runs. Record machine/software differences
and use Rahul's common evaluation protocol for all six checkpoints.

Each person writes their methods/implementation section; results and conclusions
are shared work. Tam's remaining work therefore includes supporting integration,
two assigned training runs once the pipeline works, and the environment write-up.

## Scope and source commitments

Run shell commands from the repository root. See the [setup guide](../../README.md)
for cloning and activating the environment.

Read alongside the [proposal](../references/CS_7643_Project_Proposal.pdf), pp. 2–3, and
[`plan.md`](../plan.md), sections 3–7 and 12. Your contribution is an environment
that can generate fresh on-policy experience, consistent image inputs and actions,
reproducible B0 metrics, and a documented interface for PPO integration.

The proposal commits to matched conditions and at least three final training
seeds. Your B0 episodes do not satisfy that trained-agent commitment. The milestone
PDF pp. 2–3 requires baseline results and concrete method-progress evidence.

## Progress tracker

Statuses: **complete** = implemented and verified here; **pending review** = needs
a teammate's check; **next owner** = work after the environment handoff.

| ID | Step / dependency | Status | Evidence / acceptance gate | Next owner |
|---|---|---|---|---|
| E1 | Read source requirements and define scope | Complete | This plan and handoff; deadline conflict recorded | Environment |
| E2 | Reproducible Python environment | Complete | Pinned requirements, `.venv`, successful `pip check` | Environment |
| E3 | Scenario configs and explicit actions; needs E2 | Complete as provisional defaults | Basic initial pipeline and Predict Position main experiment agreed; actions documented | Environment |
| E4 | Visual-only Gymnasium adapter; needs E3 | Complete | Shape/range, reward accounting, deterministic replay tests | Environment |
| E5 | Four observation conditions; needs E4 | Complete | Synthetic ordering/reset/isolation tests and actual image artifacts | Environment |
| E6 | Episode endings and tick counts; needs E4 | Complete | Cutoff image, death, successful map completion regression tests | Environment |
| E7 | Random baseline and data artifacts; needs E4–E6 | Complete | 20 development episodes per scenario; raw CSV/manifest/sample/GIF | Environment |
| E8 | Visual/gameplay and teammate reproduction review | Pending review | Teammate runs README commands and reviews previews/actions | Environment + reviewer |
| E9 | Choose final scenario and freeze protocol | Scenario agreed; full protocol freeze pending | Short B1 training pilot, selected cap/actions, written rationale | Environment + training |
| E10 | PPO integration and complete-loop timing | Implemented; local regression/smoke evidence in bugfixes.md | src/model.py + src/train.py; finite updates, correct bootstrap, checkpoint save/load | Training |
| E11 | Learned baseline and matched history experiment | Next owner | B1/M1 results, actual budgets, ≥3 final training seeds | Training + evaluation |

## Step-by-step workflow

### Step 1 — Reproduce setup (about 15–30 minutes)

1. Follow README clone/setup commands in your WSL/Linux terminal or macOS Terminal.
2. Run `python -m pip check` and `python -m pytest -q`.
3. Confirm the complete test suite passes, including simulator and trainer regression tests.
4. Record any machine-specific installation issue here, with the exact command
   and error. Do not call a failed machine reproduction complete.

Output: locally runnable environment. Reviewer: training teammate.

### Step 2 — Understand and review the controls (about 20 minutes)

1. Read `configs/basic.json` and `DoomEnv.description()` in `src/env.py`.
2. Confirm index 0 is no-op; indices 1 onward map to the listed single buttons.
3. Read `docs/decisions.md` before changing rewards, caps, or action combinations.
4. Collect Basic using the README command. Inspect the GIF and channel image.
5. Compare raw and preprocessed frames: target visibility, no HUD, expected action
   effects, and channel order. Mark the human review below when actually done.

Output: reviewed observations/actions and no unintended privileged inputs.

### Step 3 — Verify the data contract (about 20–30 minutes)

1. Read `docs/handoff.md` sections on observations and endings.
2. Inspect `sample_transitions.npz`: observations, actions, rewards, next observations,
   termination/truncation flags, tics, and final-image validity.
3. Inspect `episodes.csv`: one row per complete episode, seeds and tick counts.
4. Compare `summary.json` to raw episode rows. The SD is across episodes.
5. Confirm manifests contain package versions, configuration and source/scenario
   hashes. Keep the failed original run listed rather than deleting its history.

Output: the training teammate can use `make_env()` without guessing shapes or masks.

### Step 4 — Evaluate candidate feasibility (about 30–60 minutes plus PPO pilot)

1. Review the existing Predict Position and Take Cover B0 artifacts.
2. Reproduce each with the provided commands if validating on another machine.
3. Check reward availability and whether motion survives 84×84 preprocessing.
4. Ask the training owner to run a small B1 learning pilot and measure the complete
   collection-plus-update loop. Random collection throughput is insufficient.
5. Use the agreed Predict Position main scenario. Basic remains the initial pipeline check; use pilots to assess feasibility without choosing settings by the largest early B1/M1 gap.
6. Update `docs/decisions.md` with scenario, date, reviewer, reasons, and configuration.

Output: freeze the remaining protocol choices; scenario selection itself is complete.

### Step 5 — Handoff and support (about 30 minutes)

1. Send teammates the repository revision and links to README, handoff, decisions,
   validation, run registry, and selected artifact directories.
2. Training owner builds B1 first using the same environment factory.
3. Review one PPO rollout together: pixel scale, stored action log-probabilities,
   value predictions, final observations, and episode masks.
4. Ensure M1 changes only input construction/channels, keeping environment and
   budget consistent. Do not add another frame stack around this environment.
5. Evaluation owner reuses the agreed action mapping/rewards/episode caps/seeds.
6. Report owner uses real data and labels B0 and implementation progress honestly.

Output: another teammate can reproduce your work and begin the next dependency.

## Working schedule

The source PDF deadline is November 4 at 11:59 p.m. ET; the November 6 line in
`plan.md` is unresolved. This is a suggested sequence, not an assumed team agreement.

| Target | Your work | Teammate dependency |
|---|---|---|
| Nov 1 | E1–E7 implementation/evidence; begin E8 | Training can start integration now |
| Nov 2 | Finish human/reproduction review; help resolve E9 | Short B1 pilot; freeze scenario |
| Nov 3 | Audit data and support rollout integration | Learned baseline evaluation and report draft |
| Nov 4 before noon | Freeze reviewed environment/result artifacts | Report figures/table and final checks |

## Remaining acceptance checklist

- [x] Environment has explicit, reproducible observation and action contracts.
- [x] No model input contains privileged game variables.
- [x] History order, reset padding, worker isolation, and shuffle behavior tested.
- [x] Natural termination and external truncation handled separately.
- [x] At least ten random episodes completed (20 each for all three scenarios).
- [x] Metrics, manifests, samples, and previews saved.
- [x] Dependencies, reproduction commands, and next-owner work documented.
- [ ] Human reviews gameplay and target visibility after resizing.
- [ ] Teammate reproduces tests and a random run on their own machine.
- [x] Team agrees on Basic initial pipeline and Predict Position main experiment.
- [ ] Team freezes episode caps/actions and confirms course PPO-library rules.
- [ ] Training owner verifies final-observation bootstrapping in the chosen library.

Reviewer: __________  Review date: __________  Revision: __________

## If something fails

- Installation: preserve the error, check Python/platform against official wheel
  support, and use the same known-working machine for the milestone if necessary.
- Flat/sparse reward: inspect actions/gameplay before tuning; keep candidate choice
  separate from final hypothesis testing.
- Wrong images or reset leaks: stop dependent runs, fix and retest, invalidate
  affected experiments explicitly.
- Slow simulation: measure the full PPO loop before adding workers. Each worker
  needs its own environment. Preserve identical budgets/settings across conditions.
- Schedule pressure: prioritize the validated environment, evaluated B0, and B1
  integration. Extra experiments do not replace the required baseline evidence.
