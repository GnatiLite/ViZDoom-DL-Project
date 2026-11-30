# Current project status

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
