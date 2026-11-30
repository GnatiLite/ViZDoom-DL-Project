# Current project status

## Final results complete — November 30

All twelve final models (seeds 0/1/2 × four conditions) and their 50-episode
argmax evaluations are complete. Verified budgets, configs, fresh training,
checkpoint hashes, finite update logs and episode-summary calculations. See
[the complete results bundle](../results/final_training/README.md).
History averages 18.00% success versus 11.33% single, 7.33% repeated and 11.33%
shuffled, with high across-seed variability; no robust ordering benefit is established.
All supplied runs used WSL/CUDA. A stale seed-2 single copy
was archived and replaced by the verified completed copy without editing raw records.
Remaining: final baselines, figures, report and review. The shared bundle now
contains all three seeds; model checkpoints remain in ignored local storage.
Earlier pending-training statements below are historical and superseded.


## Final integration review

Latest validation: 61 tests passed in 22.27 seconds; pip check and CUDA preflight
passed. Current documentation links, Bash command syntax and artifact exclusions
passed. Unsupported PyTorch now fails closed instead of loading unrestricted
pickle; the frozen source hash includes this fix. Seed fix, final configs,
platform-independent instructions, and small evidence bundles are included in the
final integration. Historical validation counts/status entries below remain as
an investigation record. Windows/macOS corrected-protocol behavioral validation
is still pending; WSL-only success is not proof of cross-platform equivalence.


**Platform-independent instructions:** choose WSL/Linux, macOS, or native
Windows based on your machine, then choose a validated CPU or CUDA device.
Platform choice is independent of the assigned training seed. Keep the same
validated platform/device for all four conditions within one training seed.
See [platform setup](reproduction.md#11-wsl-macos-and-native-windows).


## Final branch review — November 30, 2026

- Full suite: 60 tests passed in 26.04 seconds; pip check passed.
- `python -m scripts.check_final_protocol` passed on the selected WSL/CUDA machine.
  It checks frozen source/scenario hashes, Python/packages/builds and GPU before
  teammates run the final commands. It consumes no evaluation seeds.
- Current documentation links and Bash block syntax passed; git diff --check passed.
- Raw Windows packages, model weights, input arrays and local outputs are excluded
  from the committable file set. New curated/config/script files total about 310 KB.
- Fetched origin/main has no commits missing from this branch. Local seed fixes,
  frozen settings and this review still need committing/pushing before teammates
  can receive them. No commit, merge, or push was performed during this check.

## Frozen protocol — November 30, 2026

Tam authorized the tested settings and waived further team approval. Final
settings are frozen in [the protocol](protocol.md#frozen-final-study-november-30)
and `configs/final_protocol.json`; use `configs/train_predict_final.json`.

- Corrected seeding; choose a validated platform/device independently of seed ownership.
- Twelve fresh models: four conditions × seeds Tam=0, Caleb=1, Rahul=2.
- 102,400 decisions each; lr=3e-4, entropy=.01, reward_scale=1.0; other tested PPO
  settings unchanged; checkpoint interval 12,800, final checkpoint selected.
- Argmax evaluation, seeds 2000–2049; no final-set tuning.
- Sixty tests and all four end-to-end smoke checks passed. Seed-10 pilots remain
  weak (single 3/20, history 0/20, random 2/20); this limitation is accepted and
  documented. Lower-lr/higher-entropy options are not part of this protocol.
- Remaining work: share/commit the frozen source snapshot, run the twelve fresh
  models, aggregate results and complete the report. No further approval gate.
- This update does not start final training, commit or push files. The base commit
  alone does not contain the local seed fix; normalized source hashes identify it.

The entries below preserve the investigation chronology and are superseded by
this frozen status wherever they mention pending approval or unknown causes.

# Historical investigation log

## November 29 preparation update

Tam is working on `tam/final-experiments`, based on shared revision `a3b59e7`.
The supplied work split assigns Tam=0, Caleb=1, Rahul=2. Your earlier PPO fixes
are merged into main; the older November 4 narrative below is historical.

- Both disputed checkpoints are available locally and match their original
  Windows evaluation SHA-256 hashes; Rahul need not resend identical weights.
- Two fresh CUDA evaluation processes per model each reproduced 1/20 successes
  and mean return -0.00805. Episode outcomes and checked protocol fields match
  between repeats. First differing episode versus saved Windows data: seed 1003.
- All 56 tests passed, including comparison-tool and four-condition wrapper tests.
- Native input probes passed shapes/reset copies/history/repeated checks, but
  exposed first-reset versus later-reset input differences at the same seed.
  Fresh instances match, and subsequent resets match. Cause remains unconfirmed;
  investigate simulator initialization before claiming seed-only reproducibility.
- Runtime, commands, original comparisons, and input hashes are in the
  [preparation bundle](../results/experiments/tam_wsl_repeatability_20261129/README.md).
- [Reproduction](reproduction.md#8-wsl-repeatability-and-windows-comparison) has
  comparison commands and prepared seed-0 training commands. Environment/report
  prose is in [protocol](protocol.md#environment-and-reproducibility-report-draft).

Still pending: Rahul's fresh Windows runs and decision traces, lifecycle/seeding
investigation, validated common runtime or discrepancy resolution, agreed final
settings, four final seed-0 models, and final report integration. Development
seeds only were used; final seeds remain reserved. No commit or push was made.

## Historical November 4 record


Updated November 4, 2026 (Eastern Time). Basic is the agreed initial pipeline;
Predict Position is the agreed main experiment. Implementation completion does
not mean the research hypotheses have been established.

| Owner | Completed | Remaining |
|---|---|---|
| Tam | ViZDoom adapter, actions, preprocessing/history, regression checks, CUDA seed-0 pair and checkpoint audit | Support learning diagnostics, teammate reproduction and environment write-up |
| Caleb | CNN/PPO, checkpoints/resume and training logs | Investigate weak learned strategies; validate PACE ICE; freeze matched training budget/settings |
| Rahul | Checkpoint evaluation, paired metrics and plots | Reproduce shared-checkpoint discrepancy; aggregate final seeds and report results |
| Team | Basic/Predict Position scenario agreement | Full protocol freeze, paired seed assignments, ≥3 training seeds per primary condition, controls and final evaluation |

At the time of this historical record, allocation Tam=0, Caleb=1, Rahul=2 was
a proposal; the November 29 work split above supersedes that status. Do not tune each teammate's run independently.

## Verification and fixes

The latest pre-commit review passed **50 tests in 23.33 seconds**, including both
report input layouts. The earlier fix-review suite passed 49 tests. `pip check`
passed during that review; the latest `git diff --check` also passed.
Native Basic and Predict Position single/history training–evaluation–plotting and
single-frame resume smoke checks passed on CPU. The full seed-0 pair and subsequent
checkpoint audit ran on CUDA. macOS and PACE ICE validation remain outstanding.

Fixed: resume uses saved configuration rather than a changed/missing external
path; cumulative update counts survive resume; throughput uses session decisions
and time; episodes log exact ending decisions; conflicting resume logs are
rejected; previous manifest provenance is retained; checkpoints carry action
labels/vectors; invalid/non-finite PPO inputs are checked; singleton normalization
is finite; shared restricted checkpoint loading handles legacy NumPy scalars;
report plots accept episode endings before the checkpoint boundary.
See [protocol](protocol.md) for compatibility and timing limitations. The fix
review did not identify a root cause for the cross-platform score discrepancy.

## Rahul’s 10,240-decision milestone experiment

The [shared experiment record](../results/experiments/rahul_predict_seed0/README.md)
now documents the setup, original files, checkpoint selection and runnable figure
reproduction. Windows 11/CUDA with PyTorch 2.11.0+cu128 was used for a seed-0
Predict Position comparison: 10,240 decisions per condition, 20 deterministic
development episodes each. Both original evaluations report mean return 0.4465
and 10/20 successes.

The baseline requested 100,096 decisions but was interrupted after the 15,872
logged update. Its valid 10,240-decision periodic checkpoint was selected; history
was trained fresh to match it. The baseline’s failed manifest is preserved and
does not mean that the saved checkpoint is unusable. The report figures in
`results/milestone/rahul_predict_seed0/` describe this earlier comparison.
They are separate from the 102,400-decision pilot below. Both experiments use
seed 0 and must not be counted as independent matched training replications.

## Seed-0 pilot and audit

Both fresh Predict Position runs completed 102,400 decisions / 400 PPO updates on
CUDA. Single took 887.27 s; history took 846.79 s. All logged update statistics
were finite, with consecutive update counts. Evaluation checkpoint hashes matched
the saved weights, and raw episode rows reproduced the summaries.

| Condition | Decisions | Development success | Mean return | Trace entropy |
|---|---:|---:|---:|---:|
| Single | 50,176 | 1/20 | -0.00835 | 0.6343 |
| Single | 102,400 | 1/20 | -0.00835 | 0.0171 |
| History | 50,176 | 1/20 | -0.00825 | 0.0595 |
| History | 102,400 | 1/20 | -0.00825 | 0.3124 |

The intermediate and final returns match on every development episode per
condition. Single succeeds on seed 1000; history on 1003. The 0.0001 difference
in mean return provides no convincing evidence of a history advantage.

Single repeats the same actions at both checkpoints: turn right, attack, four
right turns, then attacks until the episode ends. Its mean selected-action
probability rises from 0.7064 to 0.9973. History changes from an initial right turn
followed by attacks to early attacks followed by turns/no-ops; every full sequence
changes but outcomes do not. Contact sheets show rotation toward the right wall
in final history. These are observations on this development set, not proof that
the CNN ignores inputs or that further learning is impossible.

Next investigate the early firing strategy before increasing budgets: inspect
sampled versus argmax behavior and controlled exploration/timing pilots. Any chosen
change must be applied equally to both conditions and documented before restarting
matched runs. Keep these low-score runs as evidence. The audit did not run these
additional learning experiments or consume held-out final seeds.

The [committable evidence bundle](../results/experiments/tam_predict_seed0/README.md)
contains raw metrics and traces. Full GIFs/checkpoints remain in ignored local
folders. The [detailed original audit](archive/experiment_audit.md) is preserved.

## Cross-machine discrepancy and provenance

Rahul's Windows evaluations at 10,240 decisions report 10/20 successes and mean
return 0.4465 for each model. WSL replay of those same checkpoints gives 1/20 and
-0.00805 on both CPU and CUDA. Distinct model weights and predominantly repetitive
local actions were verified. CPU versus GPU alone does not explain the difference.
Compare initial frames, actions, rewards and software versions on the original
Windows runtime before claiming cross-platform reproducibility.

The seed-0 runs used uncommitted fixes. Recorded HEAD `5e62220` alone does not identify
that working tree. The evidence bundle records collection-time source hashes and
package versions; they must not be represented as retroactively verified training
source hashes. Commit the reviewed code when ready, then tell teammates the exact
revision. No commit/push has been performed by this reorganization.

The supplied milestone PDF says November 4 at 11:59 p.m. ET; the original plan's
November 6 date is unverified. Confirm any extension with the course.

## Reorganization verification

Current guides were consolidated and historical records archived. All checked
Markdown file links resolve. The 29 copied evidence files match their originals
and SHA-256 inventory. Plot regeneration from the curated bundle reproduced the
four checkpoint/condition scores. The reusable `scripts.audit_checkpoints` CLI
completed all four CUDA traces, two intermediate evaluations and plotting, with
returns/ticks matching the original evaluations. `git diff --check` passed.
No files were staged and no commit or push was made.

Latest documentation review: 101 local Markdown file/heading links resolved,
current setup/reproduction shell blocks passed syntax checks, and no ignored
weights, caches or local-run artifacts appeared in the untracked candidate list.
Repeated commands were removed from folder READMEs in favor of the central
reproduction guide. Nothing was staged, committed or pushed.

## November 30: seed-conversion cause identified

Windows trace comparison and fixed-action WSL experiments identify two issues:
ViZDoom 1.3.2 converts generated unsigned engine seeds through signed `atoi`
(Windows traces match INT_MAX clamping), and our first reset consumes an extra RNG
draw during initialization. All eight supplied Windows trajectories were reproduced
image-for-image and reward-for-reward by emulating that conversion on WSL.
The ten successful Windows evaluation seeds coincide exactly with the ten
out-of-signed-range generated engine seeds. See the
[cause analysis and reproduction](../results/experiments/seed_cause_20261130/README.md).
This supersedes the earlier unknown-cause status. A portable seeding/lifecycle fix
still needs implementation and validation before claiming cross-platform equivalence.

## November 30: portable seeding implemented and validated locally

The overflow and first-reset issues now have an implemented correction. All 60
tests passed; all four conditions match across fresh and repeated resets. The
original checkpoints each score 3/20 on the new development mapping, identically
across two CUDA repeats. This is an evaluation-distribution change, not improved
training. See [corrected-protocol evidence](../results/experiments/portable_seeding_20261130/README.md).
Rahul's PPO settings already match the shared defaults apart from checkpoint
frequency; his historical 50% score does not justify switching runtime or settings.
Windows verification and final protocol freeze are still pending.

## November 30: freeze candidate and learning pilots

The machine-readable candidate is `configs/final_protocol.json` (proposed, no team
approvals or approved commit). It proposes 102,400 decisions × 4 conditions × 3
training seeds, a common WSL runtime, last-checkpoint selection, and 50 reserved
argmax evaluation episodes. See the [freeze checklist](protocol.md#final-study-freeze-candidate-november-30).

Four-condition training→checkpoint→evaluation smoke checks passed. Fresh seed-10
single/history pilots each completed 25,600 decisions with finite metrics. Single
scored 3/20 at mid/final checkpoints; history 0/20 at both. Random scored 2/20;
always attack/no-op each scored 0/20. These are weak development outcomes, not
proof of a history effect. Lower-learning-rate/higher-entropy candidates remain
untested. Team review of this limitation, or bounded further development testing,
is needed before final approval. Raw evidence and reproduction commands are in the
[pilot bundle](../results/experiments/freeze_pilot_20261130/README.md).
No final training or reserved-seed evaluation was performed. No commit or push.
