# Project execution plan: visual history for PPO in ViZDoom

> November 4 integration update: Basic is the agreed initial pipeline; Predict Position is the main experiment. See [bug fixes and reproduction status](status.md) for current fixes, verification, and unresolved cross-machine results. Earlier dated evidence below is retained as history.

Prepared November 1, 2026, for the group with CS 7643 students.

**Historical research plan:** environment, training, evaluation and plotting are now implemented. The original schedule/design text below is retained for context; current instructions live in the README. Use the [root README](../README.md) for
current installation and run commands, [progress tracker](status.md) for task
status, and [handoff](protocol.md) for the training interface. Paths and shell
commands in this plan are relative to the repository root, not `docs/`.

**Deadline discrepancy:** the supplied milestone PDF says **November 4, 2026,
11:59 p.m. ET**. The November 6 date retained in the original paragraph below is
unverified; use November 4 for planning unless Canvas confirms an extension.

**Milestone deadline: November 6, 2026, at 11:59 p.m. Eastern Time.** Aim to submit by 9:00 p.m. ET that day. The official final-project deadline is not specified in the supplied documents; confirm it in Canvas before scheduling final runs.

**Start here:** agree on roles and a small scenario today, implement and validate the environment, evaluate a random policy, then train and evaluate the single-frame PPO baseline. Start the report immediately in parallel with implementation. Do not wait for the four-frame agent to work before collecting baseline evidence.

## 1. Sources, current status, and scope

This plan is based on:

- [Project proposal](references/CS_7643_Project_Proposal.pdf), pp. 1–3: research question, CNN actor-critic with PPO, single-frame versus four/five-frame inputs, controlled comparison, at least three training seeds per primary condition, simulator data collection, and risks. Page 4 supplies existing literature references.
- [Milestone instructions](references/milestone_report_instructions.pdf), pp. 1–2: deadline, submission rules, report sections, and baseline requirements; p. 3: **rubric for groups with CS 7643 students**; p. 5: hypothesis guidance.

At planning time, this workspace contained the two source PDFs and no project implementation, checkpoints, or experiment results. This does not establish whether team members have code elsewhere. First inventory any existing work and reuse verified components. The steps below describe the original execution plan. Current completion status is tracked in [progress.md](status.md); PPO training and evaluation are implemented; final matched experiments remain pending.

Labels used below:

- **Required:** a milestone instruction or applicable rubric requirement.
- **Proposal commitment:** something the team promised in its proposal, particularly for the completed project.
- **Recommended:** an execution choice introduced by this plan. Change it if pilot evidence justifies doing so, and document the change.

The project question remains: **under matched training conditions, does recent visual history improve a PPO agent's performance in a partially observable ViZDoom scenario?** The deliverable is a controlled study, not a requirement to prove that frame stacking wins. Four recent observations cannot establish long-term memory or full observability; limit claims accordingly.

## 2. What the milestone must contain

Follow the CS 7643 rubric even where the general prose gives a weaker target. In particular, use at least **five** citations, not merely three, and write **4–5 pages** of main text while respecting the five-page maximum.

| Requirement | Points | Concrete evidence to prepare | Source |
|---|---:|---|---|
| Formatting | 8 | 4–5 main-text pages in the course ICLR template; readable figures and tables | Instructions pp. 1, 3 |
| Problem importance and goals | 8 | Clear question about recent visual history and partial observability | p. 3 |
| Scope, assumptions, inputs/outputs, training conditions | 8 | Selected scenario, observation shape, discrete actions, PPO training setup | p. 3 |
| Teaser/draft figure | 2 | Single-frame and stacked-frame pipelines with actor/value outputs | p. 3 |
| Related-work survey | 4 | At least five relevant citations in the text | p. 3 |
| Understanding and connection to approach | 8 | Explain what each line of work contributes and how this study differs | p. 3 |
| Three specific, testable hypotheses | 8 | H1–H3 with interventions, outcomes, controls, and experiments | pp. 2–3, 5 |
| Concrete technical approach | 8 | End-to-end environment-to-PPO workflow | p. 3 |
| Implementation-level detail | 8 | Preprocessing, network, loss, rollout collection, hyperparameters, reset rules | p. 3 |
| Evaluation procedure and metrics | 8 | Seed partitions, budgets, episode counts, reward aggregation, uncertainty | p. 3 |
| Dataset/data-collection pipeline | 4 | On-policy simulator rollouts and the fields collected | p. 3 |
| Evaluated baseline | 8 | Actual baseline numbers using the proposed protocol | pp. 2–3 |
| Method results or implementation effort | 8 | Four-frame results if available; otherwise concrete pipeline evidence | pp. 2–3 |
| Next steps | 10 | Milestones through the end of semester, timeline, risks, mitigations, success criteria | p. 3 |
| **Total** | **100** | | |

Submission requirements:

- One PDF per group on Gradescope; add every team member to the group submission.
- Use the ICLR template downloaded from Canvas, and list Caleb James Keener, Rahul Ganapathi Natraj, and Tam Le Nguyen as authors.
- References do not count toward the main-text page limit.
- An appendix is allowed **only for figures, with no additional text**. Keep required explanation, hypotheses, methods, and analysis in the main text; do not rely on an appendix to fit them.
- Include Introduction, Related Work, Problem Decomposition & Detailed Technical Approach, Experiments and Results, and Next Steps.

**Important distinction:** although the purpose statement broadly allows implementation effort when results are unavailable, the explicit experiment instructions require baseline results. Method results are optional at this milestone if implementation progress is documented. Plan for actual evaluated baselines, not a proposal-only submission.

## 3. Team coordination

Suggested assignment, to be confirmed by the team rather than treated as an existing agreement:

| Role | Suggested owner | Responsibility | First handoff |
|---|---|---|---|
| Environment and data | NA | Scenario configuration, action mapping, observations, frame stack, smoke tests | Working environment and saved sample observations |
| Training and experiments | NA | PPO configuration, baseline, checkpoints, resource budget, run registry | Reproducible single-frame training command and pilot log |
| Evaluation and report | NA | Shared evaluation, plots, hypotheses, ICLR report integration | Report skeleton, metrics definition, and figure/table placeholders |
| Review | All three | Verify fairness, inspect failures, check claims, approve submission | One teammate reproduces another's short run |

If code already exists elsewhere, assign roles around that work. Each task needs one owner, one reviewer, and a status. Hold a 15-minute check-in daily until submission: completed artifacts, current blocker, next handoff, and remaining compute hours.

### Immediate checklist

1. **First 20 minutes:** locate existing code/results, identify the training machine, record CPU/GPU/RAM and access constraints, and confirm each person's availability.
2. **Next 20 minutes:** obtain the ICLR template; create a shared repository/report location and a run log; assign the roles above. Verify course rules on third-party RL implementations before choosing the PPO implementation.
3. **Next 30 minutes:** open a small ViZDoom scenario, inspect available buttons, reward rules, episode ending conditions, and screen observations. List at most two candidate scenarios.
4. **Next 30 minutes:** run random actions, save a short gameplay clip or observation sequence, and confirm complete episodes and nonconstant rewards.
5. **Final 20 minutes:** freeze a provisional scenario and observation/action convention, start the single-frame pipeline, and put the report headings and rubric checklist into the template.

**Done when:** each person has a concrete task, the report exists, the simulator produces usable observations/rewards, and the next dependency is identified. If simulator setup is blocked, record the error and move report/evaluation work forward while the environment owner resolves it.

## 4. Experimental scope and decisions to freeze

### 4.1 Primary comparison

- **B0: random policy**, uniformly sampling the same allowed discrete action list. This provides a quick sanity reference and immediate baseline numbers.
- **B1: single-frame CNN + PPO**, the primary learned baseline promised in the proposal.
- **M1: four-frame CNN + PPO**, the proposed method. Choose four rather than leaving “four or five” unresolved.
- **A1: repeated-current-frame CNN + PPO**, a control with four identical copies of the current image.
- **A2: shuffled-history CNN + PPO**, a control that keeps the newest image fixed and randomly permutes the three older images.

B0 and B1 are the two milestone baselines. M1 is the milestone stretch goal and the main final-project comparison. A1/A2 are final-project ablations; their designs and hypotheses should already appear in the milestone report. Do not add DQN, recurrent PPO, custom maps, or large hyperparameter sweeps before the core comparison works.

### 4.2 Decision record

Create `docs/decisions.md` and fill these fields before launching comparable training runs:

| Decision | Recommended starting choice | What to record |
|---|---|---|
| Scenario | One small built-in scenario with manageable controls and changing visual state | Exact scenario/config/map files, reward rules, episode limit, reason motion/history might matter |
| Pilot selection | At most two candidates | Setup time, random-policy outcomes, pilot learning, throughput; choose for feasibility, not the largest observed stacking advantage |
| Frame representation | Grayscale, resized to 84 × 84 | Conversion, interpolation, crop/HUD policy, channel order |
| History length | Four observations for M1 | Oldest-to-newest ordering and reset padding |
| Action set | A short explicit list of legal button combinations | Index-to-button mapping, including whether no-op is present |
| Action repeat | Start with 4 simulator ticks per decision | Actual ticks elapsed, early termination behavior, and reward accumulation |
| Reward | Unmodified selected-scenario reward initially | Every component and scale; distinguish raw return from any later training normalization |
| PPO implementation | Existing tested implementation if permitted | Library/version or code source, modifications, required attribution |
| Training seeds | Three paired seeds for final experiments | Example IDs 0, 1, 2; environment worker seed derivation |
| Training budget | Determine from pilot throughput | Total agent decisions summed over all environments, not per worker |
| Evaluation mode | Deterministic action selection for primary evaluation | Same choice for every learned condition; separate any stochastic-policy analysis |
| Checkpoint rule | Final checkpoint at the fixed budget | Avoid choosing checkpoints on final evaluation outcomes |

These are proposed defaults, not measured optimal settings or course requirements. If a candidate has no useful reward signal or almost no relevant motion, reject it during the pilot and record why. After freezing the study, a null result is not a reason to change scenarios until stacking wins.

**Milestone scope gate:** select a feasible scenario by the end of November 1. If scenario selection is unresolved, use the simplest working candidate for preliminary results, explain its limitations, and clearly separate any later scenario change from those results.

## 5. Three CS 7643 research hypotheses

Use these as proposed hypotheses, with the final scenario and budget filled in before experimentation. They are not conclusions.

### H1: Recent history improves task performance

**Statement:** in the selected scenario, a PPO agent receiving four chronological observations will achieve a higher mean undiscounted evaluation return than a single-frame PPO agent after the same training interaction budget, averaged over at least three training seeds.

- Independent variable: single-frame versus four-frame observation.
- Primary dependent variable: mean return per evaluation episode, first averaged within each trained seed and then across seeds.
- Experiment: B1 versus M1; identical environment, action list, repeat, preprocessing, PPO settings, and total decisions.
- Secondary outcomes: learning-curve area and scenario-appropriate success/combat/survival metrics.
- Evidence: per-seed scores, average difference, and uncertainty. A consistent positive difference supports H1; mixed, negligible, or negative differences do not establish the expected benefit.
- Limitation: four channels increase first-layer parameters relative to one channel. H2 checks whether temporal information explains improvement beyond this difference.

### H2: Distinct past observations matter beyond duplicated input channels

**Statement:** at the same training budget, four distinct chronological observations will yield higher mean evaluation return than four copies of the current observation, with identical four-channel CNN architectures and PPO settings.

- Independent variable: true history `[x(t-3), x(t-2), x(t-1), x(t)]` versus repeated current frame `[x(t), x(t), x(t), x(t)]`.
- Dependent variable: mean evaluation return and paired difference across training seeds.
- Experiment: M1 versus A1; both trained from scratch under their own input construction, with matching architecture and parameter count.
- Why it matters: this is an information ablation, not a history-length hyperparameter sweep.
- Interpretation: M1 above A1 supports a benefit from distinct history beyond duplicated-channel capacity. It does not prove a particular internal motion representation.

### H3: Consistent temporal order helps use recent history

**Statement:** at the same training budget, chronological four-frame observations will produce higher mean evaluation return than observations with the three older frames randomly permuted and the current frame kept last, under matched four-channel architectures and PPO settings.

- Independent variable: stable chronological order versus randomized order of historical frames.
- Dependent variable: mean evaluation return; inspect motion-related failures qualitatively as supporting evidence.
- Experiment: M1 versus A2. Apply the shuffle during both training and evaluation of A2 so that the primary comparison is not only a test-time distribution shift. Use a recorded independent shuffle RNG seed.
- Keep the same four source images and newest-frame position. After reset, duplicate frames may make the permutation irrelevant until history fills.
- Interpretation: a positive gap supports the usefulness of a stable order under this intervention. Shuffling also changes optimization difficulty, so it is not conclusive proof that the network explicitly estimates velocity.

**Decision rule for all hypotheses:** report the effect size and all seed-level outcomes; distinguish a supported directional pattern from an inconclusive small-sample result. With only three training seeds, avoid strong statistical-significance or generalization claims. If practical significance is needed, choose and justify a scenario-specific return difference using pilot reward scale before final runs; do not invent a percentage after seeing results.

## 6. Implementation tasks, in dependency order

This section describes the planned full pipeline. `src/env.py`, `src/wrappers.py`,
`src/collect_random.py`, scenario JSON configs, and tests now exist. Training,
learned-policy evaluation, and plotting modules are still proposed. See the
[root README](../README.md) for the current directory map and runnable commands.

### Step 1 — Establish a reproducible project

**Owner:** training lead, reviewed by environment lead. **Target:** November 1.

1. Inventory existing work; create a repository if none exists.
2. Create an isolated Python environment compatible with the selected ViZDoom/PyTorch/RL stack. Verify installation instructions against official documentation on the actual machine.
3. Start with one environment process. Add parallel workers only after the single-process pipeline works; use a guarded entry point for Windows multiprocessing.
4. Record the working Python/package versions, operating system, hardware, and code revision. Freeze the environment after the smoke test succeeds.
5. Establish the following minimal structure; equivalent names are fine if everyone agrees:

```text
configs/                 # Shared environment/PPO settings and condition overrides
src/env.py               # Scenario loading, actions, observations, episode semantics
src/wrappers.py          # Preprocessing, chronological/repeated/shuffled inputs
src/train.py             # Seeded training, logging, checkpoints
src/evaluate.py          # Shared episode evaluation and raw metrics
src/plot_results.py      # Regenerates report tables/figures from saved data
tests/                   # Focused checks for stacks, endings, shapes, metric counts
docs/decisions.md         # Frozen choices and reasons for changes
results/env_setup/run_registry.csv    # Preserved environment setup runs; manually maintained
results/                 # Metrics and small derived summaries
checkpoints/             # Saved policies; do not commit large files by default
figures/                 # Report-ready visuals
report/                  # ICLR source, bibliography, compiled milestone PDF
README.md                # Setup and exact reproduction commands
```

**Done when:** another teammate can create the environment, initialize the simulator, and run one complete episode using the recorded instructions.

### Step 2 — Implement the environment and data contract

**Owner:** environment lead. **Dependency:** Step 1.

1. Load the selected scenario and explicitly enumerate available controls. Build a discrete action index mapping; do not silently allow different combinations between conditions.
2. Return visual observations, rewards, separate termination/truncation indicators, and diagnostic information. Keep privileged simulator variables out of model input; use them only for metrics where appropriate.
3. At each decision, execute the chosen action for the configured repeat duration or until episode end. Accumulate reward for that decision and count actual simulator ticks.
4. Preprocess to the agreed grayscale 84 × 84 frame. Use the same crop, resize, and normalization for every condition.
5. Choose one normalization boundary. A simple convention is storing uint8 images in the rollout buffer and converting to float/[0,1] at model input. Verify that the RL library does not divide by 255 a second time.
6. Distinguish true task endings from external cutoff truncations according to the chosen task definition. Do not assume every timeout has the same semantics. Preserve the final observation needed for value estimation before any automatic reset.
7. Keep environment seeds reproducible and log initial conditions where possible.

**Collected rollout fields:** observation, action, reward, terminated flag, truncated flag, old action log-probability, value prediction, and the next/final observation needed for return estimation. This is on-policy simulator data; generate fresh rollouts for each PPO collection/update cycle rather than describing a static labeled dataset.

**Checks:** legal action mapping; expected observation shape/range; complete episode; reward accounting; true terminal versus external cutoff behavior; saved sample frames; seeded replay consistency where supported.

**Done when:** at least 10 random-policy episodes finish without errors, rewards and episode lengths are logged, and a teammate verifies the observations/action mapping against gameplay.

### Step 3 — Implement the four observation conditions

**Owner:** environment lead. **Dependency:** Step 2.

1. B1 returns shape `(1, 84, 84)` before batching.
2. M1 returns `(4, 84, 84)` with channels ordered oldest to newest.
3. At reset, fill all four slots with the first observation. After every decision, drop the oldest and append the new frame. Never carry frames across episodes or vectorized environments.
4. Interpret “consecutive” as consecutive **agent observations**. With action repeat 4, adjacent stored observations are normally four simulator ticks apart; four observations span roughly 12 ticks from oldest to newest, not four raw ticks. State this in the report.
5. A1 duplicates the latest frame into all four channels on every step.
6. A2 selects the same four frames as M1, permutes the older three, and keeps the newest last. Store the observation actually used to select an action in the PPO rollout; do not reshuffle stored observations during optimization.
7. Use distinguishable synthetic frames to verify chronological order, reset isolation, duplicated-frame equality, and shuffle preservation of frame content/current-frame position.

**Done when:** one debug visualization displays all channels for each condition and the checks pass for episode boundaries. Implement M1 first; A1/A2 may wait until after the milestone.

### Step 4 — Build or configure CNN actor-critic PPO

**Owner:** training lead. **Dependency:** Steps 2–3 for the relevant condition.

Recommended explicit architecture, if compatible with the selected implementation:

| Layer | Definition | Output for a batch of 84 × 84 inputs |
|---|---|---|
| Input | C = 1 for B1; C = 4 for M1/A1/A2 | `N × C × 84 × 84` |
| Conv 1 + ReLU | 32 filters, 8 × 8 kernel, stride 4, no padding | `N × 32 × 20 × 20` |
| Conv 2 + ReLU | 64 filters, 4 × 4 kernel, stride 2, no padding | `N × 64 × 9 × 9` |
| Conv 3 + ReLU | 64 filters, 3 × 3 kernel, stride 1, no padding | `N × 64 × 7 × 7` |
| Flatten + linear + ReLU | 3136 → 512 | `N × 512` |
| Policy head | 512 → number of allowed actions | Categorical logits/probabilities |
| Value head | 512 → 1 | Estimated discounted return |

If a library introduces additional actor/value layers, specify the actual architecture instead of copying this table unchanged. Print model summaries and parameter counts. With the table above, increasing input channels from 1 to 4 adds 6,144 first-layer weights; all four-channel conditions should have identical parameter counts.

Training contract:

1. Collect fresh on-policy transitions with stored old log-probabilities and values.
2. Compute discounted return targets and generalized advantage estimates using correct episode masks.
3. Optimize the clipped PPO objective with value loss and entropy bonus.
4. Shuffle rollout minibatches for optimization, not the already-stored visual histories.
5. Log finite losses, entropy, approximate KL/clip statistics when available, episode return, decisions, simulator ticks, and elapsed time.
6. Save configuration and checkpoint together. Verify loading and evaluation before launching long jobs.

For the report, define `r_t(theta) = pi_theta(a_t|o_t) / pi_old(a_t|o_t)` and the minimized objective:

```text
L = -E[min(r_t A_t, clip(r_t, 1-epsilon, 1+epsilon) A_t)]
    + c_v E[(V_theta(o_t) - R_target_t)^2]
    - c_ent E[H(pi_theta(.|o_t))]
```

Explain each term and how rollout returns/advantages are produced. Actual implementation conventions, such as value-loss factors or normalization, must match the write-up.

Proposed pilot settings, to be validated rather than described as tuned:

| Setting | Starting value |
|---|---|
| Optimizer / learning rate | Adam / 3e-4 |
| Discount / GAE lambda | 0.99 / 0.95 |
| PPO clip range | 0.2 |
| Value / entropy coefficient | 0.5 / 0.01 |
| Maximum gradient norm | 0.5 |
| Rollout length | 256 decisions per environment |
| Number of environments | Start at 1; consider 4 only after verification |
| Minibatch / epochs per rollout | 64 / 4 |
| Advantage normalization | Enabled and recorded |
| Training action selection | Sample categorical policy |
| Reward normalization | Off initially |

Keep batch size compatible with rollout size. If a pilot setting changes, apply the same chosen setting to the matched comparison and restart comparable runs when needed.

Implementation references: [Stable-Baselines3 PPO documentation](https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html) documents PPO, CNN policies, and frame-stacking support; use it if the course permits this library. [Gymnasium's time-limit guidance](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/) explains why true termination stops value bootstrapping while an external truncation normally retains it. Correctly handle the final observation and stop advantage recursion across resets; do not bootstrap from a new episode's first frame.

**Done when:** a short B1 run performs several finite updates, saves/reloads a policy, and produces evaluation episodes. A four-channel forward pass and short update establish M1 implementation progress even before a useful policy is learned.

### Step 5 — Measure cost and choose a feasible budget

**Owner:** training lead. **Dependency:** working short training/evaluation run.

1. Benchmark the full collection-plus-update loop for B1 and M1 separately, after startup overhead. Record decisions/second, peak memory, and evaluation cost.
2. Use a short pilot, for example 10,000–20,000 decisions if feasible. Pilot performance is diagnostic, not a final multi-seed result.
3. Estimate serial training time as `sum(B_condition / measured_decisions_per_second_condition)` across planned runs, then add evaluation time and at least 30% contingency.
4. Round budgets to achievable rollout boundaries and record actual decisions. Keep compared runs at the same effective budget.
5. Choose a milestone budget `B_m` that allows B1 evaluation and writing by November 3. A budget such as 100,000 decisions is only a planning example; use measured cost and learning behavior to choose it.
6. Set a later final budget `B_f` using available compute and pilot learning curves. If six primary runs will not fit, lower the common budget or improve throughput before dropping the three-seed proposal commitment.

Use this ledger:

| Condition | Training seeds | Budget/run | Measured decisions/s | Estimated train hours | Evaluation hours | Status |
|---|---|---|---|---|---|---|
| B1 single | 0, 1, 2 | TBD | TBD | TBD | TBD | Not started |
| M1 history | 0, 1, 2 | TBD | TBD | TBD | TBD | Not started |
| A1 repeated | 0, 1, 2 | TBD | TBD | TBD | TBD | Planned after milestone |
| A2 shuffled | 0, 1, 2 | TBD | TBD | TBD | TBD | Planned after milestone |

The final design is 12 trained runs across four conditions, excluding pilots; the primary proposal comparison is six runs. M1 is reused across H1–H3, so do not retrain it separately for each hypothesis.

**Done when:** the team has a documented affordable budget and a prioritized run queue: B1 first, M1 next, then additional primary seeds, then A1/A2.

## 7. Evaluation protocol and required artifacts

**Owner:** evaluation lead. Build this while the environment/training leads work.

### 7.1 Separate training, development, and final evaluation

- Training seeds control initialization, policy sampling, and environment RNG streams. Use the same list of at least three training seed IDs across final conditions; this pairs replication IDs without claiming identical trajectories.
- Use a separate fixed development episode-seed list for pilot decisions and learning curves, for example 1000–1019.
- Reserve a disjoint final evaluation list, for example 2000–2049, for frozen final comparisons. Different seed IDs are a practical separation convention, not a guarantee of novel maps or independent game states; verify scenario seeding behavior.
- Use the same evaluation scenario, seeds, episode cap, action repeat, rewards, and action-selection convention across conditions. Reset history for every episode.
- Proposed episode counts: 20 per checkpoint for development; 50 per trained run for final evaluation. These are recommendations, not course requirements; reduce only with a documented reason and retain equal protocols across compared conditions.
- Milestone pilot/development scores are acceptable if labeled as such. Do not call repeatedly inspected development episodes an untouched test set.
- Use the final fixed-budget checkpoint for the main comparison. If choosing a best checkpoint, predeclare a development-only selection rule and use untouched evaluation episodes afterward.

### 7.2 Metrics

| Metric | Definition | Use |
|---|---|---|
| Episode return | Sum of original scenario rewards over an episode, undiscounted | Primary performance metric |
| Seed-level mean return | Mean of evaluation episode returns for one trained model | Unit for comparing trained seeds |
| Across-seed mean and sample SD | Mean and variability of the seed-level means | Main final comparison; include all individual seed scores |
| Episode length | Agent decisions and actual simulator ticks to episode end | Behavior diagnostic, not automatically “higher is better” |
| Learning curve | Development mean return versus cumulative training decisions | Sample efficiency and convergence |
| Normalized learning-curve area | Trapezoidal area over a shared decision range divided by its length | Secondary sample-efficiency summary |
| Training throughput | Total decisions divided by elapsed training seconds | Compute feasibility and method cost |
| Scenario-specific outcome | Success rate, kills, survival time, or ammunition efficiency only if meaningful and available | Explain what changes in gameplay |

Choose at most two scenario-specific outcomes after inspecting the task. For example, longer episodes can mean better survival or slower task completion; define the intended interpretation. Do not claim a survival or combat improvement from return alone if the chosen scenario does not measure it.

For each training seed `s`, compute `m_s = mean(return over evaluation episodes)`. Report `mean(m_s)` and sample SD across `m_s`. For paired comparisons compute `d_s = m_s(method) - m_s(control)` and show every `d_s`. Episode variability for one policy is not variability across training runs. If only one seed is complete at the milestone, label `n_train = 1` and report episode variability separately; do not manufacture an across-seed error bar.

### 7.3 Logs and outputs

Create one evaluation row per episode, with at least:

```text
run_id, condition, training_seed, checkpoint_decisions, eval_split,
eval_episode_seed, policy_rng_seed, episode_return, episode_decisions,
episode_ticks, terminated, truncated, wall_seconds
```

Add scenario-specific metrics only when supported. For B0, set training seed/checkpoint to not applicable and record random-policy RNG seeds. Keep a run manifest containing resolved configuration, code revision, software versions, hardware, start/end time, status, checkpoint path, and reason for any failed run. Do not silently drop failed or poor-performing seeds.

Required report artifacts to produce:

1. **Teaser figure:** single frame or four-frame stack → CNN → policy and value heads → action/environment/reward loop. Label the manipulated variable and equal training conditions. A diagram is sufficient; do not invent reward curves.
2. **Main results table:** B0, B1, and M1 if available; return, variability type, number of training seeds/evaluation episodes, budget, and selected task metric.
3. **Learning curve:** actual B1 return versus decisions; overlay M1 only if available at comparable budgets. State smoothing, aggregation, and what any shaded region represents.
4. **Progress evidence:** sample stacked observations, successful update logs, module status, and throughput. Use this to document M1 if its performance results are unavailable.
5. **Optional qualitative panel:** representative success and failure episodes selected by a declared rule, such as the first success and first failure in a fixed evaluation list, rather than only visually impressive runs.

**Done when:** the plotting script regenerates every reported number/plot from saved raw metrics and a reviewer can trace each result to its run and checkpoint.

### 7.4 Current collection command and planned training commands

The implemented random-policy collector uses JSON scenario configs. Run from the
repository root after activating `.venv`:

```bash
python -m src.collect_random --config configs/basic.json --condition history --episodes 20 --output results/local/basic_random_02
```

Use a new output directory on each run. This records development B0 metrics;
see the [handoff](protocol.md) for artifact schemas. The environment setup registry
is [results/env_setup/run_registry.csv](../results/env_setup/run_registry.csv),
and it is maintained manually when results are promoted to preserved evidence.

**Future interfaces:** `src.train`, `src.evaluate`, `src.plot_results`, and
`configs/base.yaml` below are not implemented. They are retained as design examples,
not commands to run during setup.

These commands will work only after the named scripts/configuration files have been implemented. They illustrate the intended reproducible interface; replace example budgets with the frozen budget.

```powershell
python -m src.evaluate --config configs/base.yaml --policy random --episodes 20 --split dev
python -m src.train --config configs/base.yaml --condition single --seed 0 --total-steps 100000
python -m src.train --config configs/base.yaml --condition history --seed 0 --total-steps 100000
python -m src.evaluate --checkpoint checkpoints/single_seed0_final.zip --episodes 20 --split dev
python -m src.plot_results --input results --output figures
```

Choose checkpoint extensions and exact flags to match the implementation. Log the commands that actually ran in `README.md` and the run registry.

## 8. Milestone schedule: November 1–4, 2026

All dates and times below use Eastern Time. Adapt start times to the team's availability while preserving the dependencies and submission buffer.

| Date | Environment lead | Training lead | Evaluation/report lead | End-of-day acceptance gate |
|---|---|---|---|---|
| Nov 1 | Select scenario; random episodes; preprocessing and action mapping | Set up environment; B1 model; finite training updates; throughput pilot | Download template; report skeleton; hypotheses; metrics; teaser draft | Frozen provisional scenario, working rollout, random baseline metrics, assigned tasks |
| Nov 2 | Validate stack order/reset; M1 wrapper and debug image | Train and evaluate B1; save/reload checkpoint; start M1 if B1 works | Integrate methods and ≥5 citations; generate first results table/curve | Actual learned-baseline numbers, working evaluation, concrete method-progress evidence |
| Nov 3 | Review episode semantics and sampled gameplay | Complete matched M1 pilot if feasible; additional seeds only if time permits | Full 4–5-page draft; honest result interpretation; final-project next steps | Complete draft with actual baseline results and every rubric item represented |
| Nov 4, before noon | Cross-check configuration against report | Freeze result artifacts and record unfinished runs | Replace placeholders; regenerate figures/tables; verify references | Stable submission candidate; no dependency on a long unfinished experiment |
| Nov 4, noon–6 p.m. | Review method descriptions and figures | Audit numbers, budgets, seeds, units, and reproducibility | Compile and visually inspect every PDF page; enforce page limit | All three teammates review the PDF and checklist |
| Nov 4, by 9 p.m. | Available for submission verification | Available for submission verification | Designated submitter uploads one PDF and adds group members | Gradescope receipt and uploaded PDF verified |
| Nov 4, 9–11:59 p.m. | Buffer for genuine corrections | Buffer for genuine corrections | Verify final submission remains correct | Official cutoff: 11:59 p.m. ET |

### If time or compute runs short

1. Preserve the required baseline evaluation, hypotheses, implementation evidence, report quality, and submission buffer.
2. Reduce the common preliminary training budget and clearly label partial training. A weak baseline is still a real result if its setup and limitations are reported honestly.
3. Drop milestone M1 performance results before sacrificing baseline evaluation or report completion; show the implemented M1 pipeline instead.
4. Report one-seed preliminary runs as one-seed runs, and explicitly retain the proposal's three-seed comparison as unfinished final-project work.
5. If B1 cannot run by November 3, include evaluated B0 as the simple baseline, explain its limited strength, document the exact PPO blocker, and make B1 the first recovery task. This is a fallback with a weaker research reference, not a claim that the promised learned baseline is complete.
6. Defer A1/A2 execution, extra scenarios, more history lengths, and broad tuning. Include their concrete designs in the milestone and schedule them afterward.
7. Never use estimated, hypothetical, or fabricated numbers as experimental results. “Not run” is preferable to a misleading result.

## 9. How to write the 4–5-page milestone report

Target five pages of main text, including figures/tables, with references afterward. The allocations below are approximate and sum to five pages.

| Section | Page budget | What to write |
|---|---:|---|
| Introduction and teaser | 0.65 | Problem, motivation, exact scope, inputs/outputs, hypothesis motivation, pipeline figure |
| Related Work | 0.65 | At least five citations with a clear connection to the study |
| Problem Decomposition & Detailed Technical Approach | 1.80 | Formal RL setup, H1–H3, preprocessing, model, objective, collection/training details, evaluation |
| Experiments and Results | 1.30 | Baselines, setup, actual table/curve, progress since proposal, interpretation and limitations |
| Next Steps | 0.60 | Dated or relative milestones, remaining experiments, owners, risks, final success criteria |

### Introduction

State that observations are partial views, not complete game states. Specify the actual input dimensions and policy/value outputs. The robotics input/output example in the instructions is illustrative; do not copy its dimensions or waypoint outputs into this project. Explain that training uses simulator rewards rather than supervised action labels. Include the teaser figure in the main text.

### Related Work

Start from the proposal's bibliography. Read and verify the relevant claims before citing; avoid expanding the survey at the expense of implementation and analysis.

| Existing proposal reference | Connection to explain |
|---|---|
| Mnih et al. (2015), DQN | Visual control and the context for learning from image observations |
| Schulman et al. (2017), PPO | The selected policy-optimization method |
| Kempka et al. (2016), ViZDoom | Why this simulator supports the study |
| Hausknecht and Stone (2015), DRQN | Recurrent memory as a related approach to partial observability |
| Lample and Chaplot (2017), Doom RL | Prior deep RL in the same broad game domain |
| Optional: Dosovitskiy and Koltun (2017) | A contrasting predictive approach to acting |

Use at least five in the actual discussion, not merely in a bibliography. Describe this project's contribution as a controlled study of short visual history, not a claim to have invented frame stacking or PPO. Explain why recurrent memory and auxiliary prediction are outside the core comparison.

### Technical approach

Include the actual architecture, channels, temporal spacing, discrete action set, reward, rollout procedure, loss, key hyperparameters, seeds, budgets, and evaluation rules. Present H1–H3 compactly with a corresponding experiment for each. Identify changes since the proposal, such as selecting four frames and a specific scenario, with the rationale.

### Experiments and Results

Explain B0 and B1 at a high level and why they are useful references. Give each result's training budget, training-seed count, and evaluation-episode count. Separate training curves from evaluation curves. State whether M1 is implemented, smoke-tested, partially trained, or fully evaluated. A module-status table can document progress if M1 results are not ready. Interpret negative/flat results and possible implementation or task limitations without claiming the hypothesis is proven.

### Next Steps

Summarize the schedule below rather than pasting this entire plan. Include completion of the three-seed primary comparison, the two targeted controls, analysis, final report preparation, and a response to compute/sparse-reward risks. Confirm the final deadline before assigning final dates.

## 10. Plan after the milestone through the final submission

The dates below are proposed work windows, **not official course deadlines**. Let `F` be the confirmed final-project deadline. If it is earlier than these windows, compress them while reserving the last three days for analysis and submission preparation.

| Window | Priority and work | Required output / exit criterion |
|---|---|---|
| Nov 5–7 | Resolve milestone feedback and implementation blockers; confirm F; freeze final protocol and budget | Reviewed configurations, reliable save/load/evaluation, feasible compute ledger |
| Nov 8–14 | Complete B1 and M1 at ≥3 training seeds each using the same final budget | Six complete primary runs, raw evaluation metrics, H1 effect estimates |
| Nov 15–21, or earlier if F requires | Train A1 and A2 at the same three seeds/budget; reuse M1 comparison | Six control runs, H2/H3 comparisons, documented failures and limitations |
| After runs, no later than F minus 3 days | Audit data, regenerate plots, review representative gameplay, write conclusions | All claims traceable to artifacts; no unexplained missing runs; final analysis frozen |
| F minus 3 days through F minus 1 day | Prepare final report and any separately required artifacts after reading final instructions | Team-reviewed submission with correct final format and requirements |
| Before F | Submit with a buffer and verify uploaded artifact/group membership | Verified receipt and archived reproduction instructions |

Final scientific success means a valid, reproducible comparison and an evidence-based answer to the hypotheses, including null or negative outcomes. A higher score for stacking is an expected outcome to test, not a condition for honestly completing the project. Delivering all planned ablations requires completing A1/A2; if they cannot be completed, explicitly mark H2/H3 as unresolved and explain the scope reduction.

## 11. Risks, triggers, and responses

| Risk / trigger | Response | Owner |
|---|---|---|
| Simulator setup still fails after a focused setup session | Save exact error/environment details; use a known working team machine; keep report/evaluation preparation moving | Environment lead |
| Random/pilot episodes almost never encounter informative reward | Inspect actions, reward settings, and gameplay; choose a more feasible scenario before protocol freeze | Environment + training leads |
| Single-frame policy nearly saturates the selected task early | Report a possible ceiling effect; only change the final study scenario through a documented protocol revision, retaining preliminary results | All |
| PPO updates contain NaNs or no apparent learning | Check image scale, action mapping, reward accounting, values/log-probabilities, reset masks, and finite gradients before tuning | Training lead |
| Old frames leak across resets or workers | Fix per-environment stack ownership; rerun affected experiments because their observations were invalid | Environment lead |
| Training is slower than compute ledger allows | Measure bottleneck; reduce logging/rendering; benchmark worker count; lower equal budgets or defer controls before launching unaffordable jobs | Training lead |
| GPU or rollout memory runs out | Store compact image observations where supported; reduce workers/rollout size consistently; record resulting configuration changes | Training lead |
| A condition uses different rewards, action repeat, or budget | Stop the comparison and reconcile configs; do not attribute the difference to history | Reviewer |
| Seed variance dominates the apparent effect | Show individual seeds and uncertainty; add seeds if feasible; report inconclusive evidence rather than selecting favorable runs | Evaluation lead |
| Team changes configs during experiments | Save immutable per-run configs and revision IDs; label incompatible runs separately | All |
| Long jobs threaten November 4 writing/submission | Freeze available results at noon; prioritize a complete report and explicit unfinished-work plan | Report lead |

## 12. Completion checklists

### Milestone evidence ready

- [ ] Scenario, action list, reward, image processing, and episode rules recorded.
- [ ] Random-policy baseline evaluated with saved per-episode metrics.
- [ ] Single-frame PPO baseline trained/evaluated, or exact blocker and random-baseline fallback disclosed.
- [ ] Method progress demonstrated with actual artifacts; available M1 results correctly labeled.
- [ ] H1–H3 each specify an intervention, measurable outcome, controls, and experiment.
- [ ] Evaluation separates training/development/final seeds and defines interaction units.
- [ ] Every table/plot traces to real logs; seed and episode variability are distinguished.
- [ ] Planned final primary comparison retains at least three seeds per condition.

### Milestone PDF ready

- [ ] Course ICLR template used; all three authors listed.
- [ ] Main text is 4–5 pages, never more than five; references excluded from that count.
- [ ] Required five sections present, with at least five discussed citations.
- [ ] Teaser/draft figure included and readable.
- [ ] Technical details reflect the actual implementation and identify remaining planned pieces.
- [ ] Baseline results, implementation progress, challenges, timeline, and success criteria included.
- [ ] No essential explanation hidden in an appendix; any appendix obeys the figures-only restriction.
- [ ] Every PDF page visually inspected for clipping, unreadable labels, broken references, and placeholders.
- [ ] All three teammates review claims and numbers.
- [ ] One group PDF uploaded to Gradescope; all members added; uploaded PDF and receipt verified before November 4, 11:59 p.m. ET.

### Final project ready

- [ ] Official final-project instructions/deadline checked separately.
- [ ] B1/M1 each have at least three completed training seeds at a matched budget.
- [ ] A1/A2 controls completed, or H2/H3 explicitly reported as unresolved.
- [ ] Final evaluation uses the frozen protocol and reserved episode seeds.
- [ ] Raw results, configurations, software versions, checkpoints, and reproduction commands archived.
- [ ] Conclusions reflect effect sizes, variability, task limitations, and any scope changes.

**Next action:** complete the first-two-hours checklist in Section 3, then work through Steps 1–5 while evaluation and report drafting proceed alongside them.
