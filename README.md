# Visual history for PPO in ViZDoom

Research question: does recent visual history improve a PPO agent under matched
training conditions? The source proposal and `docs/plan.md` describe the whole project.
The repository includes the environment, custom PPO training, checkpoint evaluation,
and result plotting. See [Rahul's evaluation workflow](docs/evaluation.md) for the
Basic validation and Predict Position experiment commands.

**For H1–H3:** [run the three-hypothesis workflow](docs/hypotheses.md) to reuse
the existing baseline/history checkpoints and train only the missing controls.

**For the milestone:** reuse the saved single-frame checkpoint and run the
[short milestone workflow](docs/milestone.md). This replaces the 12-run batch
for the current submission; the full study remains later work.

Start with [the progress tracker](docs/progress.md), then use
[the teammate handoff](docs/handoff.md) when integrating training.
The [decision record](docs/decisions.md) distinguishes implemented defaults from
the final protocol the team still needs to freeze.

## 1. Set up in WSL/Linux or macOS

Use **Python 3.12** to match the validated environment. Run WSL instructions in
an Ubuntu/WSL terminal, and macOS instructions in Terminal. The project has been
tested on Linux; macOS teammates should run the checks in section 2 to validate
it on their machines.

### A. Install prerequisites

**WSL / Ubuntu 24.04:** if Git and Python are not already installed:

```bash
sudo apt update
sudo apt install git python3 python3-venv python3-pip
python3 --version
```

Ubuntu 24.04 provides Python 3.12. On other Linux distributions or Ubuntu versions,
install Python 3.12 and its venv support using your distribution's instructions;
use `python3.12` below if `python3` points to a different version.

**macOS:** with [Homebrew](https://brew.sh/) installed:

```bash
brew install git python@3.12
"$(brew --prefix python@3.12)/bin/python3.12" --version
```

On Apple Silicon, use a native ARM64 terminal and Python installation. ViZDoom's
[macOS installation guide](https://vizdoom.farama.org/introduction/python_quickstart/#macos)
describes platform support and build dependencies. If pip needs to build ViZDoom
from source, install these dependencies and retry the requirements installation:

```bash
xcode-select --install  # Only if Command Line Tools are not already installed
brew install cmake boost sdl2 openal-soft
```

### B. Clone the repository (both platforms)

From the directory where you keep your projects:

```bash
git clone https://github.com/GnatiLite/Deep-Learning-Project.git
cd Deep-Learning-Project
```

If you already cloned the repository, enter your existing clone instead. All
remaining commands run from this repository root.

### C. Create the virtual environment

**WSL/Linux:**

```bash
python3 -m venv .venv
```

**macOS (Homebrew Python 3.12):**

```bash
"$(brew --prefix python@3.12)/bin/python3.12" -m venv .venv
```

Then, on **either platform**:

```bash
source .venv/bin/activate
python --version
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
```

Recreate the environment locally; do not copy `.venv` between machines or
operating systems. If Ubuntu reports missing `ensurepip`, install the venv package
matching your Python version (for example, `python3.12-venv`) and retry.

In each new terminal, enter your clone and activate the environment before running
project commands:

```bash
cd /path/to/Deep-Learning-Project
source .venv/bin/activate
```

Replace `/path/to/Deep-Learning-Project` with your actual clone location. Run
`deactivate` when finished.

`requirements.txt` is the single dependency file for both running the environment
and testing it. It pins the direct dependencies; pip resolves their indirect
dependencies. The full package-version snapshot used for the recorded results is
preserved in [the validation record](docs/validation.md#dependency-snapshot).

No GPU or PyTorch is needed for these environment checks. The training owner
should add the appropriate PyTorch/PPO dependencies to `requirements.txt` after checking
course rules and the training machine. Do not assume a PPO package was installed.
ViZDoom's installation guide is at
<https://vizdoom.farama.org/introduction/python_quickstart/>.

## 2. Verify the implementation

```bash
python -m pytest -q
```

This runs synthetic observation tests and real headless simulator checks. To run
only tests that do not launch Doom:

```bash
python -m pytest -q -m 'not integration'
```

The game writes `_vizdoom/` and `_vizdoom.ini` in the current directory. Run from
a writable project directory. Rendering is headless; WSLg is not required.
If you get a read-only-directory error, fix the workspace permissions rather than
running Python as root. `env.close()` must run when a script exits.

## 3. Collect a random baseline and inspect observations

```bash
python -m src.collect_random --config configs/basic.json --condition history --episodes 20 --output results/local/basic_random_01
```

Open the generated `preview.gif` and `observation_channels.png`. Read
`episodes.csv`, `summary.json`, and `manifest.json`. Each output directory must be
new; choose a new suffix on reruns. The collector refuses to overwrite evidence.

Then collect the two study candidates:

```bash
python -m src.collect_random --config configs/predict_position.json --condition history --episodes 20 --output results/local/predict_random_01
python -m src.collect_random --config configs/take_cover.json --condition history --episodes 20 --output results/local/cover_random_01
```

These commands use development episode seeds 1000–1019, random-policy seeds
4000–4019, and shuffle seed 3000. They do not consume the reserved final episode
seeds 2000–2049. `--episodes` accepts 1–20. `--sample-steps 32` (default) stores
only the first episode's first 32 decisions for debugging, limiting disk usage.
The GIF is a short prefix, not necessarily a complete episode.

Repeat with `--condition single`, `repeated`, or `shuffled` to inspect each input
condition. B0 ignores the observation, so identical action/episode seeds should
produce identical rewards regardless of the selected observation condition.

Small verified setup artifacts already exist in `results/env_setup/`; these are
development B0 results, not trained PPO results. Future scratch runs belong under
ignored `results/local/`. Preserve selected evidence deliberately for the report.

## 4. Use the environment from Python

```python
from src.env import make_env

env = make_env("configs/predict_position.json", condition="history", shuffle_seed=3000)
try:
    observation, info = env.reset(seed=0)
    # observation: uint8, shape (4, 84, 84); actions: NOOP, LEFT, RIGHT, ATTACK
    observation, reward, terminated, truncated, info = env.step(0)
    if terminated or truncated:
        observation, info = env.reset()
finally:
    env.close()
```

Supply a policy-chosen integer to `step()`. The environment does not train a model,
automatically reset, normalize rewards, or normalize pixels. Divide pixels by 255
exactly once at model input (or let the chosen RL library do it).

## 5. Install training dependencies

PyTorch is required for `src/train.py` and `src/model.py`. The correct install
command depends on your hardware:

```bash
# CPU or macOS (including Apple Silicon — MPS is auto-detected at runtime):
pip install "torch>=2.1.0"

# CUDA (Linux/Windows, CUDA 12.1):
pip install "torch>=2.1.0" --index-url https://download.pytorch.org/whl/cu121
```

After installing, pin the exact version in `requirements.txt` and record it in
`docs/validation.md`.

## 6. Train — smoke tests

Run from the repository root with the virtual environment activated. Each output
directory must not already exist. These short runs (512 decisions = 2 rollouts)
verify observation/model compatibility, finite losses, and checkpoint writing.

```bash
# Single-frame (B1) smoke test:
python -m src.train --condition single --seed 0 --budget 512 \
    --output results/local/smoke_single_s0

# Four-frame history (M1) smoke test:
python -m src.train --condition history --seed 0 --budget 512 \
    --output results/local/smoke_history_s0

# Resume the single-frame smoke run for 512 more decisions:
python -m src.train \
    --resume results/local/smoke_single_s0/checkpoint_final.pt \
    --budget 1024
```

After each run, verify:
- `results/local/<run>/manifest.json` has `"status": "complete"`
- `results/local/<run>/training_episodes.csv` has rows with finite `episode_return`
- `results/local/<run>/training_updates.csv` has finite `policy_loss`, `value_loss`
- `results/local/<run>/checkpoint_final.pt` exists and loads with `torch.load`

## 7. Train — full experimental runs

Replace `<BUDGET>` with the agreed decision budget (see `docs/plan.md §5`).
Each condition/seed pair uses its own output directory; choose a new suffix on
reruns. Do not consume final evaluation seeds (2000–2049) during training.

```bash
# B1 single-frame, seed 0:
python -m src.train --condition single --seed 0 --budget <BUDGET> \
    --output results/local/single_s0_01

# M1 four-frame history, seed 0:
python -m src.train --condition history --seed 0 --budget <BUDGET> \
    --output results/local/history_s0_01

# Resume a run (restores model, optimiser, decision count; extends to new budget):
python -m src.train \
    --resume results/local/single_s0_01/checkpoint_final.pt \
    --budget <LARGER_BUDGET>
```

Repeat with `--seed 1` and `--seed 2` for the three-seed primary comparison.
Match the same `--budget` across all conditions and seeds. See `docs/decisions.md`
for a full table of training hyperparameters and their rationale.

## Repository map

```text
Deep-Learning-Project/
├── README.md
├── requirements.txt          # Runtime and test dependencies
├── pytest.ini
├── configs/                  # Scenario settings
├── src/                      # Environment, wrappers, data collection
├── tests/                    # Unit and simulator checks
├── docs/
│   ├── README.md             # Reading order
│   ├── plan.md               # Overall project plan
│   ├── progress.md           # Your task checklist
│   ├── handoff.md            # Teammate integration guide
│   ├── decisions.md
│   ├── validation.md
│   └── references/           # Proposal and course instructions (PDFs)
└── results/
    ├── README.md
    ├── env_setup/            # Preserved baseline evidence and run registry
    └── local/                # Ignored scratch runs (created when used)
```

| Path | Purpose |
|---|---|
| `docs/plan.md` | Overall project execution plan |
| `docs/references/*.pdf` | Original proposal and milestone instructions |
| `configs/*.json` | Scenario and training hyperparameter settings |
| `src/env.py` | Native ViZDoom adapter with a Gymnasium interface |
| `src/wrappers.py` | Single, chronological, repeated, and shuffled observations |
| `src/model.py` | CNN actor-critic (shared backbone + policy/value heads) |
| `src/train.py` | PPO training loop, GAE, checkpoints, and logging |
| `src/run_hypotheses.py` | Matched H1/H2/H3 runs with existing-checkpoint reuse |
| `docs/hypotheses.md` | All-three-hypothesis commands, outputs, and limitations |
| `src/run_milestone.py` | Reuse a saved baseline and run the matched short milestone comparison |
| `docs/milestone.md` | Current reduced experiment scope and Windows command |
| `src/evaluate.py` | Fixed-seed checkpoint evaluation and per-episode metrics |
| `src/plot_report.py` | Four report figures from milestone CSVs; no retraining |
| `src/plot_results.py` | Reproducible evaluation/training figures and seed-level tables |
| `configs/train_predict_position.json` | Main-scenario training config with shared PPO defaults |
| `docs/evaluation.md` | Rahul's evaluation, analysis, and reproduction workflow |
| `src/collect_random.py` | B0 collection, raw metrics, samples, previews, provenance |
| `tests/test_environment.py` | Stack, reset, seed, reward, ending, and artifact checks |
| `docs/progress.md` | Step-by-step owner checklist and acceptance gates |
| `docs/handoff.md` | Integration/data contract and teammate interfaces |
| `docs/decisions.md` | Choices, rationale, deviations, and pending protocol freeze |
| `docs/validation.md` | Actual results and test evidence |
| `results/env_setup/run_registry.csv` | Complete and failed setup runs |

Learned-policy evaluation (`src/evaluate.py`) and result plotting
(`src/plot_results.py`) are implemented. See [the evaluation workflow](docs/evaluation.md)
for commands, metrics, seed aggregation, and current validation limits. Training
resume/counter/logging fixes remain deferred; use fresh runs for now.

**Deadline discrepancy:** the supplied milestone PDF says November 4, 2026,
11:59 p.m. ET; the first paragraph of `docs/plan.md` says November 6. Confirm any
extension in Canvas; until then use November 4 for planning. The plan retains the original proposal-stage design alongside current implementation notes.


## Report-ready graphs from existing logs

After the milestone runner completes, generate the four report figures directly
from local CSVs. No upload, checkpoint evaluation, or training is performed:

```powershell
.\.venv\Scripts\python.exe -m src.plot_report --input results/local/predict_milestone_01 --single-training results/local/predict_full_01/train_single_s0 --output results/local/predict_report_figures_01
```

See [the milestone figure instructions](docs/milestone.md#generate-the-report-figures)
for outputs, captions, and an optional four-CSV ZIP input.
