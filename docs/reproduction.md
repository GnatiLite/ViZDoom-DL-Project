# Reproduction and teammate handoff

First follow [setup](../README.md). All commands below run from the repository
root in the activated `.venv`. Use new output directories every time. Source code,
configs and a compatible runtime reproduce the workflow; exact scores across OS,
GPU/library builds are not guaranteed (see [status](status.md)).

Choose the workflow you need:

- **Regenerate existing reports:** section 4; saved CSVs/manifests are sufficient.
- **Run new experiments:** sections 1–3; install dependencies and validate the device first.
- **Replay existing models:** section 7; obtain the ignored checkpoint weights separately.
- **Prepare the handoff commit:** section 6; includes both experiment and report folders.

## 1. Train a matched Predict Position pair

These reproduce the **seed-0 pilot settings**, not a frozen final budget. Use the same
revision, config, machine, seed and budget for both conditions. Seed allocation
and final budgets need team agreement. Run sequentially:

```bash
RUN_DEVICE=cuda  # cpu or validated mps for other machines
TRAIN_SEED=0
TRAIN_BUDGET=102400

python -m src.train --config configs/train_predict_position.json --condition single --seed "$TRAIN_SEED" --budget "$TRAIN_BUDGET" --device "$RUN_DEVICE" --output results/local/repro_single_01
python -m src.train --config configs/train_predict_position.json --condition history --seed "$TRAIN_SEED" --budget "$TRAIN_BUDGET" --device "$RUN_DEVICE" --output results/local/repro_history_01
```

Check `status: complete`, `device`, 102,400 decisions and 400 updates in the saved
manifest/summary. In another WSL terminal `watch -n 1 nvidia-smi` shows GPU use;
utilization can fluctuate while CPU simulation and GPU updates alternate.
Explicit `--device cuda` does not silently fall back to CPU. A 512-decision
Predict Position pilot is useful before the full command on a new machine.

## 2. Evaluate and plot

```bash
python -m src.evaluate --checkpoint results/local/repro_single_01/checkpoint_final.pt --split dev --device "$RUN_DEVICE" --output results/local/repro_single_dev_01
python -m src.evaluate --checkpoint results/local/repro_history_01/checkpoint_final.pt --split dev --device "$RUN_DEVICE" --output results/local/repro_history_dev_01
python -m src.plot_results --evaluations results/local/repro_single_dev_01 results/local/repro_history_dev_01 --training results/local/repro_single_01 results/local/repro_history_01 --output results/local/repro_figures_01
```

`dev` defaults to 20 episodes; `final` defaults to 50 reserved episodes. Do not
use final results to tune the model or select checkpoints. The manifest includes
checkpoint hash, source/scenario hashes, package versions, seeds, action-selection
rule and verified action mapping. Add paired seed-1/2 evaluation folders to the
same plotting command after those experiments complete.

## 3. Inspect intermediate/final actions and gameplay

The reusable audit evaluates the 50,176-decision checkpoint per condition,
replays both intermediate/final policies on all 20 development seeds, verifies
returns/ticks against the evaluations, and saves action probabilities, sequences,
GIFs for seeds 1000/1001/1003, contact sheets and comparison plots.

```bash
python -m scripts.audit_checkpoints --single-run results/local/repro_single_01 --history-run results/local/repro_history_01 --single-evaluation results/local/repro_single_dev_01 --history-evaluation results/local/repro_history_dev_01 --device "$RUN_DEVICE" --output results/local/repro_audit_01
```

Requires those checkpoints and complete matching development evaluations. For a
different intermediate checkpoint, use `--intermediate checkpoint_XXXXXXXX.pt`.
Final episode data and original checkpoints are read-only inputs. Existing output
folders are rejected. This diagnostic does not train or change the policies.

## 4. Regenerate saved figures without checkpoints

Use this section to reproduce the existing reports without retraining or launching
ViZDoom. CUDA and model weights are not needed. Outputs go into new local folders
so the selected report artifacts remain unchanged.

| Experiment | Raw evidence | Selected report outputs | Compared budget |
|---|---|---|---:|
| Earlier Windows comparison | `results/experiments/rahul_predict_seed0/` | `results/milestone/rahul_predict_seed0/` | 10,240 decisions |
| Later WSL pilot | `results/experiments/tam_predict_seed0/` | `results/milestone/tam_predict_seed0/` | 102,400 decisions |

### Earlier Windows report

```bash
python -m src.plot_report \
  --input results/experiments/rahul_predict_seed0 \
  --single-training results/experiments/rahul_predict_seed0/single \
  --history-training results/experiments/rahul_predict_seed0/history \
  --output results/local/rahul_report_reproduced_02
```

Expected means: **0.4465 for both conditions**, with **10/20 successes each**.
The single-frame training log extends past 10,240 decisions because its original
job was interrupted later; the report restricts training rows to the evaluated
checkpoint budget. The history job completed at the matched budget.

### Later WSL report

```bash
python -m src.plot_report \
  --input results/experiments/tam_predict_seed0 \
  --single-training results/experiments/tam_predict_seed0/train_single \
  --history-training results/experiments/tam_predict_seed0/train_history \
  --output results/local/tam_report_reproduced_02
```

Expected final means: **-0.00835 single**, **-0.00825 history**, with **1/20 success
each**. This uses `eval_single_final/` and `eval_history_final/` in the bundle.

Each command creates four figures in PNG/PDF, `evaluation_summary.csv`,
`data_audit.json` and `figure_captions.md`. The selected WSL report additionally
has a saved `report_manifest.json` recording the inputs used when it was packaged;
`src.plot_report` does not automatically create that packaging manifest.

### Intermediate-to-final comparison

The WSL bundle also contains the 50,176-decision evaluations. To plot both budgets
alongside the complete training logs:

```bash
python -m src.plot_results \
  --evaluations \
    results/experiments/tam_predict_seed0/eval_single_mid \
    results/experiments/tam_predict_seed0/eval_history_mid \
    results/experiments/tam_predict_seed0/eval_single_final \
    results/experiments/tam_predict_seed0/eval_history_final \
  --training \
    results/experiments/tam_predict_seed0/train_single \
    results/experiments/tam_predict_seed0/train_history \
  --output results/local/tam_saved_figures_02
```

Intermediate and final returns match per condition in this saved experiment.
These two experiments are separate seed-0 pilots with different budgets/runtimes;
do not pool them as independent matched training seeds. Regenerating plots
reproduces the saved metrics, not the simulator's behavior on another machine.
The Windows checkpoints' WSL replay discrepancy remains unresolved.

See the [Windows bundle inventory](../results/experiments/rahul_predict_seed0/README.md),
[WSL bundle inventory](../results/experiments/tam_predict_seed0/README.md), and
[report folder index](../results/milestone/README.md) for provenance and file roles.

## 5. Resume only when needed

```bash
# Latest checkpoint with matching logs: extend cumulative budget.
python -m src.train --resume results/local/repro_single_01/checkpoint_final.pt --budget 204800 --device "$RUN_DEVICE"

# Older checkpoint: preserve existing logs by writing a new run directory.
python -m src.train --resume results/local/repro_single_01/checkpoint_00050176.pt --budget 102400 --output results/local/repro_single_recovery_01 --device "$RUN_DEVICE"
```

Read [resume limitations](protocol.md#checkpoints-logs-and-resume). Recovery is not
identical to uninterrupted training; extending only one condition breaks the
matched-budget comparison.

## 6. What to commit

| Commit | Reason |
|---|---|
| `src/`, `scripts/`, `tests/`, `configs/`, `pytest.ini` | Implementation, reusable audit, regression coverage and experiment settings |
| `requirements.txt`, `.gitignore`, `.gitattributes`, root `README.md` | Setup and artifact exclusions |
| `docs/` including archive and reference PDFs | Current guides and original requirements/provenance |
| `results/README.md` | Artifact directory map |
| `results/experiments/rahul_predict_seed0/` README and CSV/JSON/TXT files | Original milestone evidence and replay instructions |
| `results/experiments/tam_predict_seed0/` | Curated raw metrics, manifests, source/package inventory and action traces |
| `results/milestone/README.md` and both named report folders | Selected report plots, captions, summaries and audits |

Preserve existing tracked `results/env_setup/` evidence. The old
`results/milestone/predict_position_seed0/` moved to
`results/milestone/rahul_predict_seed0/`; stage both the old path's deletion and
the new path's files. Old docs likewise moved into `docs/archive/`.

Do **not** commit `.venv`, caches, simulator scratch files, checkpoints (`*.pt`,
`*.pth`), `results/local/`, downloaded `results/comparison_share_*/`, or Windows
`:Zone.Identifier` sidecars. Raw checkpoint files inside the experiment folders
are also ignored. Keep full gameplay GIFs local unless deliberately selected for
a report. Folder names alone do not make every file suitable for Git.

When ready to stage (these commands have **not** been executed):

```bash
git status --short
git add -A -- .gitignore .gitattributes README.md requirements.txt pytest.ini \
  src scripts tests configs docs results/README.md results/milestone \
  results/experiments/tam_predict_seed0 results/experiments/rahul_predict_seed0
git diff --cached --stat
git diff --cached --check
git diff --cached --name-only
```

Inspect the staged list before committing. Do not force-add ignored files. After
the reviewed commit, share the branch and exact commit hash. Teammates need that
revision; a clone of `main` does not include branch changes until they are merged.
No commit or push is required to regenerate local plots.

## 7. Share checkpoints separately for inference replay

CSV bundles reproduce plots and reported statistics. To rerun model inference,
obtain the weights separately through the team's file-sharing location:

| Experiment | Required weights |
|---|---|
| Windows milestone | `single/checkpoint_00010240.pt`, `history/checkpoint_final.pt` |
| WSL final evaluation | `checkpoint_final.pt` for each condition |
| WSL intermediate/final audit | Also `checkpoint_00050176.pt` for each condition |

Share training manifests/configs, exact package/OS/GPU details and the code
revision with the weights. No checkpoint download URL has been recorded in the
repository. Check SHA-256 against evaluation manifests; the WSL bundle also has
`bundle_manifest.json` with checkpoint hashes. Received `.pt` files remain
ignored wherever the reproduction commands expect them.

For the original Windows checkpoints placed in the experiment bundle:

```bash
# Set this in the current shell; use cpu or validated mps on other machines.
RUN_DEVICE=cuda
python -m src.evaluate \
  --checkpoint results/experiments/rahul_predict_seed0/single/checkpoint_00010240.pt \
  --split dev --device "$RUN_DEVICE" \
  --output results/local/rahul_single_replay_03
python -m src.evaluate \
  --checkpoint results/experiments/rahul_predict_seed0/history/checkpoint_final.pt \
  --split dev --device "$RUN_DEVICE" \
  --output results/local/rahul_history_replay_03
```

The original Windows evaluation reported 50% success; the recorded WSL CPU/CUDA
replays reported 5%. Do not overwrite the original evaluation or promise the
Windows score on another runtime. The shared checkpoint contains its resolved
environment config; its historical Windows JSON path need not exist locally.

For new paired runs, use sections 1–3. To audit the existing WSL checkpoints,
substitute `results/local/tam_predict_single_01` and
`results/local/tam_predict_history_01` for the run directories and their
`tam_predict_single_dev_01` / `tam_predict_history_dev_01` evaluation folders.
Those local folders are not included in a Git clone; obtain the weights before
attempting inference.

Preserve original manifests: absolute paths and Git status are execution-time
evidence, not paths teammates should recreate. The WSL bundle inventory maps
copies to original locations. Its packaging-time source snapshot cannot
retroactively prove the exact uncommitted trainer source used for the earlier
run. Keep that limitation in the write-up.

## 8. WSL repeatability and Windows comparison

The November 29 preparation bundle is
`results/experiments/tam_wsl_repeatability_20261129/`. It contains two fresh CUDA
runs per disputed checkpoint, exact commands, runtime/package records, and an
episode comparison. The checkpoint SHA-256 values match the original Windows
manifests. This validates package identity, not Windows/WSL equivalence.

Run the section 7 evaluation commands twice with distinct output folders and
`--split dev --episodes 20`. Then compare:

```bash
python -m scripts.compare_evaluations \
  results/experiments/tam_wsl_repeatability_20261129/single_run1 \
  results/experiments/tam_wsl_repeatability_20261129/single_run2
```

Repeat for history. To compare Windows and WSL, supply the respective evaluation
folders instead. Optionally save JSON with `--output results/local/comparison.json`
(the output must not already exist). Exit status 0 means both episode outcomes
and checked protocol fields match; 1 means a difference. Invalid/incomplete inputs
raise an error. Wall times and run names are deliberately ignored. Matching
outcomes do not prove matching actions or images. Per-decision tracing still
requires a format agreed with Rahul; the first differing episode narrows that work.

### Seed-0 commands prepared for protocol freeze

These are preparation commands, not approval to begin final runs. Set
`FINAL_BUDGET` to the team-approved decision budget and use the approved shared
config/revision/runtime. The current Predict Position config uses reward_scale
1.0 by default; Basic's 0.01 diagnostic is not an agreed Predict Position setting.

```bash
: "${FINAL_BUDGET:?Set the team-approved training budget first}"
for condition in single history repeated shuffled; do
  python -m src.train --config configs/train_predict_position.json \
    --condition "$condition" --seed 0 --budget "$FINAL_BUDGET" --device cuda \
    --output "results/local/tam_final_seed0_${condition}"
done
# Only after settings are frozen, evaluate all final checkpoints:
for condition in single history repeated shuffled; do
  python -m src.evaluate \
    --checkpoint "results/local/tam_final_seed0_${condition}/checkpoint_final.pt" \
    --split final --device cuda \
    --output "results/local/tam_final_seed0_${condition}_eval"
done
```

Use fresh output names if these directories exist. Deliver all four checkpoints,
training/evaluation manifests, configurations, logs, and software records to Rahul.
The final evaluation seeds 2000–2049 are reserved; this preparation uses only the
development seeds 1000–1019.

## 9. Trace the Windows/WSL discrepancy

Use the same `scripts/trace_discrepancy.py`, `src/env.py`, `src/wrappers.py`,
`src/model.py`, and `src/checkpoints.py` on both systems. The trace records their
raw and line-ending-normalized hashes; this avoids mistaking CRLF for code changes.
It requires restricted checkpoint loading. Do not substitute Rahul's older
`evaluate.py` or change simulator startup behavior for this diagnostic.

From the repository root, on either Windows or WSL (each command is one line):

```bash
python -m scripts.trace_discrepancy --checkpoint results/experiments/rahul_predict_seed0/single/checkpoint_00010240.pt --output results/local/discrepancy_trace_20261129/single --device cuda
python -m scripts.trace_discrepancy --checkpoint results/experiments/rahul_predict_seed0/history/checkpoint_final.pt --output results/local/discrepancy_trace_20261129/history --device cuda
```

Adjust only checkpoint/output paths if necessary. Outputs must be new directories.
This runs seeds 1000,1001,1002,1003 in order in one simulator per checkpoint,
without extra warm-up resets. Each condition folder contains `manifest.json`,
`episodes.json`, and per-seed `seed_N_decisions.json` / `seed_N_observations.npz`.
Arrays contain pre-action raw RGB images and uint8 CNN inputs, indexed by the
zero-based decision number. The model performs normalization internally. Final
inputs may repeat the last image when terminal observations are unavailable;
the decision record explicitly identifies validity. Load NPZ with allow_pickle=False.

Rahul should send both complete output folders and run the reset probe in section
8's linked evidence README. Compare one condition at a time:

```bash
python -m scripts.compare_traces results/local/discrepancy_trace_20261129/single PATH_TO_WINDOWS_SINGLE_TRACE
```

The comparator first checks shared source/protocol fields, then reports the first
exact recorded difference, including probability differences. A tiny numerical
probability difference alone does not establish a cause; inspect whether inputs,
selected actions, or transitions differ. Image arrays support visual follow-up.
Full arrays remain in ignored local outputs; share them as a ZIP outside Git.
