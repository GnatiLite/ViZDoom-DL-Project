# Reproduction and teammate handoff

## Start here: final experiment workflow

This is the workflow for the frozen final study. Sections 1–7 below also preserve
older pilot/report commands; use section 11 for new final training, not the old
pilot settings.

1. **Set up and validate your machine.** Follow [section 11](#11-wsl-macos-and-native-windows),
   using the shared code and frozen config. Run preflight, reset checks and short
   training/checkpoint/evaluation tests. Compare corrected-protocol behavior across
   platforms before pooling results. A preflight PASS alone does not prove this.
2. **Train four fresh models with your assigned training seed.** Tam uses 0,
   Caleb 1, Rahul 2. Each trains single, history, repeated and shuffled for
   102,400 decisions each. Anyone may use any validated platform; keep the same
   runtime/device across the four conditions within one seed. Total: twelve models.
3. **Evaluate every final checkpoint.** Use `--split final` on the same 50 episode
   seeds 2000–2049. Section 11's loops already evaluate after each training run.
   This produces twelve evaluation folders and 600 evaluation episodes in total.
   Do not select checkpoints or tune settings using these final scores.
4. **Send your four-model bundle to Rahul.** Include each final checkpoint,
   resolved environment/training configs, training CSVs and manifest, evaluation
   `episodes.csv`, `summary.json`, `manifest.json`, plus source revision/hashes and
   runtime record. Share weights separately from Git. Keep failed-run records.
5. **Aggregate and compare.** Rahul checks completeness and matching protocol,
   computes one mean return and success rate per model, then reports each seed and
   mean/sample SD across the three trained seeds per condition. Compare history
   minus single (H1), history minus repeated (H2), and history minus shuffled (H3)
   within each training seed. Include random/fixed-action baselines evaluated under
   the same final environment protocol; record their policy RNG/action sequence.
   Final baseline/aggregation tooling is Rahul's deliverable, not something the
   training loop automatically performs.
6. **Write and review the final report.** Each person writes their assigned methods
   sections; Rahul supplies results/figures and Caleb assembles the report.
   Everyone reviews claims, contributions, limitations and consistency with saved
   results. Preserve weak/negative results and disclose runtime differences.

| Owner | Training seed | Required models | Handoff |
|---|---:|---|---|
| Tam | 0 | single, history, repeated, shuffled | Four checkpoints + logs + evaluations |
| Caleb | 1 | single, history, repeated, shuffled | Four checkpoints + logs + evaluations |
| Rahul | 2 | single, history, repeated, shuffled | Same bundle, then aggregate all twelve |

**Training seeds 0/1/2 produce independent trained models. Evaluation seeds
2000–2049 provide the common test episodes. They serve different purposes.**
Only checkpoints and evaluations produced under the frozen final protocol count
in the twelve-model study; previous pilots are supporting evidence.


**Platform-independent instructions:** choose WSL/Linux, macOS, or native
Windows based on your machine, then choose a validated CPU or CUDA device.
Platform choice is independent of the assigned training seed. Keep the same
validated platform/device for all four conditions within one training seed.
See [platform setup](reproduction.md#11-wsl-macos-and-native-windows).


First follow [setup](../README.md). All commands below run from the repository
root in the activated `.venv`. Use new output directories every time. Source code,
configs and a compatible runtime reproduce the workflow; exact scores across OS,
GPU/library builds are not guaranteed (see [status](status.md)).

Choose the workflow you need:

- **Regenerate existing reports:** section 4; saved CSVs/manifests are sufficient.
- **Run the final study:** follow the six steps above and section 11.
- **Reproduce historical pilots:** sections 1–3; these are not final-study commands.
- **Replay existing models:** section 7; obtain the ignored checkpoint weights separately.
- **Prepare the handoff commit:** section 6; includes both experiment and report folders.

## 1. Train a matched Predict Position pair

These reproduce the **seed-0 pilot settings**, not a frozen final budget. Use the same
revision, config, machine, seed and budget for both conditions. These historical commands do not supersede the frozen final seed allocation
or budget documented above. Run sequentially:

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

### Raw Windows handoff packages

Root-level `windows_evidence_*/` and `windows_trace_*/` folders are ignored. Keep
Rahul's original packages intact locally and back them up/share them outside Git;
ignoring them is not a backup. They contain checkpoints and/or full observation
arrays. Curated small evidence under `results/experiments/`, diagnostic scripts,
and analysis notes remain eligible for commit. The seed-conversion diagnostic
expects `windows_trace_01/` at the repository root, so do not move it without
updating that command/script. A fresh clone must obtain these raw packages
separately to rerun the historical cross-platform comparison; final training does
not require them.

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

### Final execution by owner

Use [the frozen protocol](protocol.md#frozen-final-study-november-30) and
`configs/train_predict_final.json`. The budget is 102,400 decisions per model.

| Owner | Training seed | Conditions |
|---|---:|---|
| Tam | 0 | single, history, repeated, shuffled |
| Caleb | 1 | single, history, repeated, shuffled |
| Rahul | 2 | single, history, repeated, shuffled |

Each owner runs four models with their assigned training seed, giving twelve
models in total. Seed ownership does not prescribe an OS, device or machine.
Any reader should follow the platform-specific setup and commands in
[section 11](#11-wsl-macos-and-native-windows), selecting their assigned seed and
available validated device. The same seed/machine runs all four conditions.
Everyone evaluates on the same episode seeds 2000–2049; these are separate from
training seeds. Deliver checkpoints, configs, logs and evaluation files to the
results coordinator (Rahul for this team).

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

## 10. Frozen protocol and provenance

`configs/final_protocol.json` is frozen by Tam's authorization on November 30.
Use a validated platform runtime, the frozen source hashes and final config.
The recorded base commit is historical provenance; check out the branch or merge
commit containing the hash-matched final implementation. No additional
team sign-off is required. The 25,600-decision development evidence is in
`results/experiments/freeze_pilot_20261130`; final models must be fresh.

The historical `train_predict_freeze_candidate.json` is preserved unchanged for
pilot provenance. Its contents match the selected final config; use
`train_predict_final.json` for all new final jobs. Broad requirements.txt remains
a setup guide, not the exact final-runtime lock; use the versions/build recorded
in the protocol JSON and the pilot pip_freeze.txt.

## 11. WSL, macOS and native Windows

Choose your OS and device independently of your training seed. For this team,
training seeds remain Tam=0, Caleb=1, Rahul=2, but anyone may use any validated
platform. Other users should choose their experiment's assigned seed.

| Your platform | Shell | Device selection |
|---|---|---|
| WSL/Linux | Bash | `cuda` with working NVIDIA PyTorch; otherwise `cpu` |
| Native Windows | PowerShell | `cuda` with working NVIDIA PyTorch; otherwise `cpu` |
| macOS | Terminal/Bash/zsh | `cpu`; MPS requires additional validation |

Changing platform between experiments is allowed with validation and provenance.
Keep the same platform/device within each seed's four-condition comparison.
Use Python 3.12, identical source/configs and pinned simulator/preprocessing
packages. CPU on macOS is the initial supported choice; MPS requires separate
validation. PyTorch builds may differ; record them and disclose platform/seed
confounding. Within each owner's seed, all four conditions use the same machine.
Prefer a common PyTorch release where available; do not silently loosen package
pins if a platform cannot install them. Record the installation failure instead.

### New clone and environment

WSL Bash (Python 3.12 installed):

```bash
git clone https://github.com/GnatiLite/Deep-Learning-Project.git
cd Deep-Learning-Project
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

macOS Terminal (Python 3.12 installed):

```bash
git clone https://github.com/GnatiLite/Deep-Learning-Project.git
cd Deep-Learning-Project
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Windows PowerShell (Python 3.12 installed with the Python launcher):

```powershell
git clone https://github.com/GnatiLite/Deep-Learning-Project.git
cd Deep-Learning-Project
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If activation is blocked, call `.\.venv\Scripts\python.exe` in place of `python`;
no machine-wide execution-policy change is needed. Existing clones should fetch
and check out the shared commit containing these changes, not clone again. Until
merged, default main will not contain this revision. Never copy .venv between OSes.
For WSL/Windows NVIDIA installations, use the OS-specific CUDA wheel command from
https://pytorch.org/get-started/locally/ if CUDA is unavailable. Keep CPU PyTorch
on macOS; CUDA does not apply there. Run `python -m pip check` after installation.

### Validation on each platform, before final training

```bash
python -m pytest -q
python -m scripts.check_reset_repeatability --output results/local/platform_reset.json
```

Choose the device that you intend to use, regardless of your name or seed:

```bash
# CPU on any supported OS:
python -m scripts.check_final_protocol --device cpu --output results/local/platform_runtime_cpu.json
# CUDA on a configured NVIDIA Windows/WSL/Linux machine:
python -m scripts.check_final_protocol --device cuda --output results/local/platform_runtime_cuda.json
```

Run only the appropriate command. All reset-probe match fields
must be true. Compare observation hashes between platforms, then run the shared
checkpoint trace commands in section 9 using the UPDATED source on every platform.
Mac uses `--device cpu`. Preserve old traces; use new output directories. Only
WSL has been validated here; Windows/macOS success must not be assumed.
Also repeat training→evaluation with 256 decisions and `--split dev --episodes 2`
for each condition, using separate smoke folders. These are checks, not final runs.
Compare common-checkpoint episode outcomes across platforms before pooling results.
If differences persist, diagnose them or centralize evaluation; do not tune final
settings separately for each machine.

### Final training: WSL/Linux or macOS (Bash/zsh)

Set your assigned seed and chosen device. The values below are examples, not
person/platform assignments. Use seed 0, 1 or 2 as assigned; select `cuda` only
when the CUDA preflight passes.

```bash
TRAIN_SEED=0
RUN_DEVICE=cpu
```

Then run:

```bash
: "${TRAIN_SEED:?Set assigned seed}" "${RUN_DEVICE:?Set cpu or cuda}"
for condition in single history repeated shuffled; do
  python -m src.train --config configs/train_predict_final.json --condition "$condition" --seed "$TRAIN_SEED" --budget 102400 --device "$RUN_DEVICE" --output "results/local/final_seed${TRAIN_SEED}_${condition}" || break
  python -m src.evaluate --checkpoint "results/local/final_seed${TRAIN_SEED}_${condition}/checkpoint_final.pt" --split final --device "$RUN_DEVICE" --output "results/local/final_seed${TRAIN_SEED}_${condition}_eval" || break
done
```

### Final training: native Windows (PowerShell)

```powershell
$TrainSeed = 0  # Replace with your assigned seed (0, 1 or 2)
$RunDevice = "cpu"  # Use "cuda" if CUDA preflight passes
foreach ($condition in @("single", "history", "repeated", "shuffled")) {
    $run = "results/local/final_seed${TrainSeed}_${condition}"
    python -m src.train --config configs/train_predict_final.json --condition $condition --seed $TrainSeed --budget 102400 --device $RunDevice --output $run
    if ($LASTEXITCODE -ne 0) { throw "Training failed: $condition" }
    python -m src.evaluate --checkpoint "$run/checkpoint_final.pt" --split final --device $RunDevice --output "${run}_eval"
    if ($LASTEXITCODE -ne 0) { throw "Evaluation failed: $condition" }
}
```

All owners use fresh folders, 102,400 decisions/model, final checkpoints and the
same 50 evaluation seeds 2000–2049. Mac CPU may take longer; do not reduce its
budget. Share runtime records, four checkpoints, configs, logs and evaluation
outputs with Rahul. Hardware/software differences limit interpretation of
across-seed variation and timing; compare conditions within each seed/machine.


## 12. Completed final-results bundle

[results/final_training](../results/final_training/README.md) contains the twelve
completed run/evaluation records and derived seed/aggregate tables. The bundle includes all three seeds; earlier versions contained seeds 0/1 only.
See its README for verification and the stale seed-2 folder repair. Raw manifests
are preserved. Checkpoint originals are kept in ignored `results/local/`; the
final_training bundle contains shareable metrics and manifests. Final baseline
runs and report figures are still separate tasks.
