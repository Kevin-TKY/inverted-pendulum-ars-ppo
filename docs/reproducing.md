# Reproduce the benchmark

[Overview](../README.md) · [Experimental protocol](experiments.md) · [Algorithms](methods.md)

## Inspect the saved measurements

Run commands from the repository root with Python 3.10 or later. The [analysis script](../analyze.py) and [outcome chart](../plot_results.py) use only the standard library.

```bash
python analyze.py
python analyze.py docs/replication-linux.csv
python plot_results.py
```

The first command checks the saved CSV and reports time to first success, final return and motion statistics. The second regenerates [the per-seed chart](checkpoint-outcomes.svg). The [notebook](../analysis.ipynb) contains the same calculations with saved output. Open it with a Python kernel in the repository root to change the comparisons.

## Install and check

Use a Python version supported by the chosen PyTorch and MuJoCo builds. The CPU workflow uses Python 3.12.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python test.py
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`. For the numerical tests alone, use `python -m unittest tests.test_algorithms.ARSTests tests.test_algorithms.PPOTests`. The [CI workflow](../.github/workflows/checks.yml) also trains all six configurations on a short budget and reloads two controllers.

## Run the benchmark

Use the short run to check the pipeline. A single PPO update cannot establish convergence.

```bash
python benchmark.py --seeds 0 --steps 2048 --workers 1 --out artifacts/smoke
python analyze.py artifacts/smoke/results.csv
```

Run the full benchmark with defaults of five seeds, 100,000 training steps per run and three worker processes. Every worker uses one PyTorch thread. Choose a new or empty output directory for each run.

```bash
python benchmark.py
python analyze.py artifacts/benchmark/results.csv
python make_figures.py --out artifacts/benchmark
```

[benchmark.py](../benchmark.py) writes raw measurements and a comparison of PPO with λ = 1 and λ = 0. [make_figures.py](../make_figures.py) adds the learning curves, per-seed summaries, cart paths and comparison GIF. It selects the lowest-numbered seed with a perfect final evaluation per baseline. Configurations without a qualifying seed are omitted from the demonstration. The aggregate plots still include unsuccessful runs.

| Relative output | Contents |
| --- | --- |
| `run.json` | Environment, versions, CPU settings, training budget and seeds |
| `results.csv` | One row per controller, penalty and seed |
| `seeds/seed0/ars_continuous/` | Example baseline directory |
| `lambda0/seed0/ppo_discrete/` | Example PPO ablation directory |
| `train.csv` within each run | Evaluation scores and training diagnostics per update |
| `episodes/before.npz` and `episodes/after.npz` | Observation and reward sequences for the common reset |
| `policy.json` plus `ars.npz` or `ppo.pt` | Controller configuration and final inference state |

The additional `seed_summary.md` produced by the figure script averages finite first-hit times and includes short rollouts in its motion summaries. Use `analyze.py` for the tables in the project overview, which include unsuccessful seeds in the time ranking and restrict motion comparisons to equal durations.

## Train and replay one policy

```bash
python train.py --algo ars --seed 0 --steps 100000
python replay.py artifacts/seeds/seed0/ars_continuous
python train.py --algo ppo --discrete --seed 0 --steps 100000
python replay.py artifacts/seeds/seed0/ppo_discrete --seed 42
```

[train.py](../train.py) saves diagnostics, rollout snapshots and a schematic GIF without a display. Add `--kl-lambda 0` to train PPO without the KL term, or `--n-actions 7` with `--discrete` to try bins that include zero. With `--out artifacts/trial` the program appends the controller name, for example `artifacts/trial/ars_continuous`.

[replay.py](../replay.py) reloads the final controller. Seed 12345 checks every reward and compares observations with the saved trajectory within numerical tolerance. Other seeds test new initial conditions. For ARS the checkpoint includes normalization statistics. For PPO it contains a PyTorch state dictionary. Both formats are for inference, without optimizer or training RNG state.

For actual MuJoCo RGB footage, add `--video` to the training command. This optional path requires a working OpenGL context. On a headless Linux host with EGL support, set `MUJOCO_GL=egl` before starting Python. Training and the schematic GIF require no OpenGL context.
