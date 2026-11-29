# Environment setup validation

> Archived record. This file preserves earlier statements, including superseded status. Use [current status](../status.md), [protocol](../protocol.md), and [reproduction](../reproduction.md) for current guidance.

> November 4 integration update: Basic is the agreed initial pipeline; Predict Position is the main experiment. See [bug fixes and reproduction status](bugfixes.md) for current fixes, verification, and unresolved cross-machine results. Earlier dated evidence below is retained as history.

Current fix verification: **49 tests passed**, dependency check passed, and native Basic/Predict Position single/history train–evaluate–plot plus resume smoke completed on CPU. Details and limitations: [bugfixes.md](bugfixes.md#recorded-local-results).


Recorded November 1, 2026 (ET). These are actual environment/B0 development runs.
No trained PPO results or final held-out evaluation are included.

## Checks completed

- `python -m pytest -q`: **17 passed** (2.67 seconds in the recorded run).
- `python -m pip check`: **No broken requirements found**.
- All 60 primary pilot episodes completed; all accumulated rewards matched the engine total.
- Synthetic tests cover frame order, content, reset padding, copies, RNG independence, and worker isolation.
- Native tests cover Gymnasium API compliance, repeatable seeded trajectories for all three scenarios,
  external cutoff bootstrapping images, death, and successful map completion with a reset engine clock.
- Collector test covers CSV/NPZ data, exact cutoff tic counts, and refusal to overwrite a run.
- B0 trajectories agree across the four observation conditions for the common first two episodes.

## Pilot results

Each primary run uses 20 development episodes (seeds 1000–1019), uniform random
actions (policy seeds 4000–4019), and the history input wrapper. SD is **across
evaluation episodes**, not across independently trained models.

| Scenario | Mean return | Episode sample SD | Mean tics | Success | Natural ends / cutoffs |
|---|---:|---:|---:|---:|---:|
| basic | -134.9000 | 191.4831 | 167.8 | 13/20 | 13 / 7 |
| predict_position | 0.0797 | 0.3711 | 70.3 | 3/20 | 20 / 0 |
| take_cover | 276.3000 | 124.8890 | 276.3 | N/A | 20 / 0 |

The success criterion for Basic and Predict Position is at least one kill.
Take Cover uses survival tics; no success threshold is invented. Cross-scenario
return magnitudes have different meanings and must not be ranked against one another.

## Artifact links and reproduction

The successful primary runs are:

- [Basic](../../results/env_setup/basic_random_dev_v2/summary.json)
- [Predict Position](../../results/env_setup/predict_position_random_dev_v2/summary.json)
- [Take Cover](../../results/env_setup/take_cover_random_dev_v2/summary.json)

Each adjacent directory includes raw CSV, a manifest, a bounded transition sample,
a channel panel, and a gameplay GIF. The three `basic_*_check` runs contain two
episodes each and verify alternative observation conditions. They are checks,
not additional independent evidence for the history hypotheses.

Run the README commands to reproduce into fresh `results/local/` directories.
The recorded primary jobs called `collect(config_path, output, episodes=20)`
from a Python loop, with defaults `condition="history"`, `policy_seed=4000`,
`shuffle_seed=3000`, `sample_steps=32`. Their manifest command is therefore
`["-"]`; the resolved parameters and source hashes preserve the invocation details.
Example equivalent CLI command:

```bash
python -m src.collect_random --config configs/predict_position.json --condition history --episodes 20 --output results/local/predict_reproduction_01
```

## Failures retained

The original `basic_random_dev` run failed before completing an episode:
`RuntimeError: Unexpected simulator tick advance: -46/4`.
ViZDoom resets its clock on successful map completion. `src/env.py` now advances
one tic at a time with the same held action; a dedicated regression test covers
the winning transition. The failed manifest and partial CSV remain in the run
registry. Use the `_v2` results for analysis.

An earlier ad-hoc simulator launch in the restricted tool sandbox also failed
because the new workspace was read-only to that process. The same simulator ran
successfully after launching with authorized write access to this workspace.

## Limits and pending review

- These are single-machine, development-only B0 measurements.
- Source file hashes are recorded because this new repository currently has untracked files;
  commit a reviewed revision before distributing final experiment manifests.
- Collection speed includes simulator resets and debug output; it is not PPO training speed.
- The short GIF does not capture every full episode; inspect additional episodes if needed.
- A channel panel was inspected during implementation; full gameplay/action review and
  independent teammate reproduction are still pending.
- Final scenario selection, training-library compatibility, full PPO timing, and learned
  baseline results remain next-owner work.
- External episode caps deliberately override native timeout settings; see `decisions.md`.

## Training dependency addition (Nov 2, 2026)

`torch>=2.1.0` added to `requirements.txt` for `src/model.py` and `src/train.py`.
Validated install on macOS 15 x86_64: `torch==2.2.2` (CPU/MPS build from PyPI).
For PACE ICE, use the CUDA wheel — see `requirements.txt` comment for the command.
Pin the exact version here after installing on each training machine.

Smoke tests (finite losses, checkpoint save/load, CSV logs) are pending the
project venv being set up with torch on a machine where ViZDoom also builds.

## Dependency snapshot

The environment setup originally recorded the following full package versions.
This is provenance for the existing results, not a second installation file.
Use the root `requirements.txt` for normal setup. Indirect dependencies can resolve
to newer versions on a future install; compare them here when investigating
reproducibility differences.

```text
# Validated Python 3.12 environment/data + test dependency snapshot.
# PDF reading was a one-time development aid and is not required by this project.
cloudpickle==3.1.2
Farama-Notifications==0.0.6
gymnasium==1.4.0
iniconfig==2.3.1
numpy==2.5.4
packaging==26.3
pillow==13.0.0
pluggy==1.7.0
pygame-ce==2.5.8
Pygments==2.21.0
pytest==9.2.0
typing_extensions==4.16.0
vizdoom==1.3.2
```

## Pre-push review

Reviewed November 1, 2026 (ET), after the documentation and folder reorganization.

- Full working-directory suite: **17 passed** (3.18 seconds).
- A clean temporary copy containing only Git-eligible files: **17 passed**
  (2.70 seconds), using the already-installed Python environment.
- The clean copy successfully ran the documented collector CLI with Basic,
  `single`, one episode, and a fresh local output directory: return 57, 34 tics.
  This is a smoke check, not an additional research result in the run registry.
- `pip check` found no broken requirements.
- Local documentation links/anchors and saved result counts, return mean/sample SD,
  episode seeds, NPZ readability, and successful-run source hashes checked out.
- Git-eligible files totaled approximately 3.3 MB; the largest was an approximately
  807 KB preview GIF. Virtual environments, scratch results, runtime files,
  checkpoints, and caches are excluded by `.gitignore`.
- A basic scan of publishable text files for common private-key and credential-token
  patterns found no matches. Historical manifests intentionally retain local
  filesystem paths and machine metadata as provenance; these are not runtime paths
  required by teammates.

The clean-copy simulator initially crashed inside the restricted tool sandbox;
identical code passed when launched outside that sandbox. This check does not
establish the exact native failure cause. Use a normal writable terminal session
for simulator checks. No implementation change was required by this review.

This was not a fresh dependency installation or a macOS execution test. Independent
teammate reproduction, macOS validation, final protocol agreement, and PPO
integration remain pending. No commit or push was performed by this review.
