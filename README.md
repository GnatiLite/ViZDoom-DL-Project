# Visual history for PPO in ViZDoom

**Platform-independent instructions:** choose WSL/Linux, macOS, or native
Windows based on your machine, then choose a validated CPU or CUDA device.
Platform choice is independent of the assigned training seed. Keep the same
validated platform/device for all four conditions within one training seed.
See [platform setup](docs/reproduction.md#11-wsl-macos-and-native-windows).


**Final protocol frozen (November 30):** use
[`configs/train_predict_final.json`](configs/train_predict_final.json) and the
[final execution guide](docs/protocol.md#frozen-final-study-november-30).
All twelve models use corrected seeding with the platform guidance in section 11 of the reproduction guide.
The tested settings were authorized by Tam; no further team approval is required.


Compare a single image with four-frame history using a custom PyTorch CNN/PPO
agent. **Basic is the initial pipeline check; Predict Position is the agreed main
experiment.** Environment, training, checkpoint evaluation and plotting are
implemented. The complete three-seed final study is available in
[results/final_training](results/final_training/README.md), including twelve models'
metrics and aggregate tables. History has the highest mean success but substantial
seed variability; see the bundle for results and limitations.

## Setup: WSL/Linux and macOS

Use Python 3.12. On Ubuntu 24.04, install prerequisites if missing:

```bash
sudo apt update
sudo apt install git python3 python3-venv python3-pip
```

On macOS with Homebrew:

```bash
brew install git python@3.12
```

Clone and enter the repository on either platform:

```bash
git clone https://github.com/GnatiLite/Deep-Learning-Project.git
cd Deep-Learning-Project
```

Create the environment with **one** platform-specific command:

```bash
# WSL/Linux (use python3.12 if python3 is not Python 3.12)
python3 -m venv .venv

# macOS
"$(brew --prefix python@3.12)/bin/python3.12" -m venv .venv
```

Then on either platform:

```bash
source .venv/bin/activate
python --version
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m pytest -q
```

Use the branch/revision containing this handoff; until it is merged, a default
clone of `main` may not contain these fixes. Run all project commands from the
repository root. Recreate `.venv` locally rather than copying it across machines.
The full suite requires PyTorch and launches headless ViZDoom; no display is needed.
macOS and PACE ICE still need teammate validation. If macOS must build ViZDoom,
see the [official installation guide](https://vizdoom.farama.org/introduction/python_quickstart/#macos)
for build prerequisites; the previous setup used `cmake boost sdl2 openal-soft`
and Xcode Command Line Tools.

## Verify CUDA

```bash
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA build:', torch.version.cuda); assert torch.cuda.is_available(), 'CUDA unavailable'; print('GPU:', torch.cuda.get_device_name(0)); print(torch.ones(1, device='cuda'))"
```

Validated CUDA setup: RTX 4060 Laptop GPU, PyTorch 2.15.0+cu132.
`requirements.txt` allows multiple PyTorch builds; it is not a universal GPU lockfile.
If CUDA is unavailable, select an appropriate wheel using the
[PyTorch installer](https://pytorch.org/get-started/locally/).
Use `--device cuda` explicitly for GPU runs. On macOS use `--device cpu` or a
validated `--device mps`; CUDA is not the macOS path. Do not mix runtime results
without recording the machine/software differences.

## Run one complete Basic check

Choose `RUN_DEVICE=cuda` on a configured NVIDIA machine or `RUN_DEVICE=cpu` otherwise.
Every output directory must be new; change the suffix when repeating a command.

```bash
RUN_DEVICE=cpu
python -m src.train --config configs/train.json --condition single --seed 0 --budget 512 --device "$RUN_DEVICE" --output results/local/basic_single_smoke_02
python -m src.evaluate --checkpoint results/local/basic_single_smoke_02/checkpoint_final.pt --split dev --episodes 2 --device "$RUN_DEVICE" --output results/local/basic_single_eval_02
```

Check `manifest.json` for `status: complete` and the chosen device. Repeat with
`--condition history` and different output directories to check four-frame input.
For random-policy images and previews:

```bash
python -m src.collect_random --config configs/basic.json --condition history --episodes 20 --output results/local/basic_random_02
```

## Main experiment and saved results

Follow [the reproduction guide](docs/reproduction.md) for the exact matched
Predict Position commands, evaluation, plotting, resume, and checkpoint sharing.
Do not use the trainer's default Basic config for the main experiment.

The [earlier milestone experiment](results/experiments/rahul_predict_seed0/README.md)
records the 10,240-decision Windows comparison, its interrupted baseline, and
the unresolved WSL replay discrepancy.

A compact [seed-0 evidence bundle](results/experiments/tam_predict_seed0/README.md)
contains training/evaluation CSVs and provenance for plotting without model weights.
New checkpoint weights and diagnostic GIFs stay outside Git; selected historical
previews and report images remain tracked. New training need not reproduce
identical scores across platforms.

## Documentation and repository layout

| Path | Purpose |
|---|---|
| [docs/protocol.md](docs/protocol.md) | Environment/model contract, action mapping, seeds, metrics and resume rules |
| [docs/reproduction.md](docs/reproduction.md) | Runnable workflows; files to commit and files to share separately |
| [docs/status.md](docs/status.md) | Team progress, verified fixes, pilot findings and unresolved work |
| [docs/plan.md](docs/plan.md) | Original research plan and proposal commitments |
| [docs/archive/](docs/archive/README.md) | Dated handoff, validation and milestone records; not current instructions |
| `docs/references/` | Original proposal and course PDFs |
| `src/`, `configs/`, `tests/` | Implementation, explicit experiment settings, regression/simulator tests |
| `scripts/audit_checkpoints.py` | Intermediate/final checkpoint action traces and gameplay inspection |
| [results/](results/README.md) | Preserved evidence and ignored local outputs |

Start with this README and the reproduction guide; the historical documents do
not need to be read to run the project. No automatic commit or push is part of setup.
