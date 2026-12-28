# Inverted Pendulum Control with ARS and PPO

English · [繁體中文](README.zh-Hant.md) · [日本語](README.ja.md)

**All four controllers score 1,000. Why do the carts and poles move so differently?**

ARS and PPO use the same scoring rule. The pole starts nearly upright. Every 0.04 seconds, the controller sends a command to the cart. A step earns one point if the pole ends the step within 0.2 radians (about 11.5°) of vertical and all state values are finite. Otherwise, the step earns zero and the episode ends immediately. **Balancing for 1,000 steps (40 seconds) earns a perfect score.**

![Four policies balancing from the same starting state, with pole angle plotted over time](docs/controllers.gif)

*For this demo only, I selected the lowest-numbered training seed that earned 1,000 in the final evaluation for each controller. All four start from the same state so you can compare 40 seconds of motion at 5× speed. [Selected seeds](docs/experiments.md#what-equal-returns-conceal)*

I implemented **Augmented Random Search (ARS)** in NumPy and **KL-penalized Proximal Policy Optimization (PPO)** in PyTorch. Across 30 training runs in MuJoCo, I compared how quickly each method reaches full return, whether it still scores 1,000 at the end, and how much motion the score hides.

[Explore the notebook](analysis.ipynb) · [All 30 runs](docs/results.csv) · [Methods](docs/methods.md) · [Run locally](#run-locally)

## What a perfect score hides

The reward places no direct cost on small oscillations, cart displacement or control effort. In the animation, both continuous controllers keep the pole nearly vertical. Yet the ARS cart reaches a peak displacement of about 0.06 m from the center of the rail, compared with 0.80 m for the PPO cart.

A continuous controller can push gently or stop pushing. The six discrete commands exclude zero. Even close to equilibrium, a discrete policy has to choose a direction.

| Controller | Full-length rollouts | Mean absolute tilt | Mean peak cart displacement |
| :--- | ---: | ---: | ---: |
| Continuous ARS | 3/5 | 0.00174 rad | 0.087 m |
| Discrete ARS | 5/5 | 0.02659 rad | 0.254 m |
| Continuous PPO | 3/5 | 0.00183 rad | 0.454 m |
| Discrete PPO | 5/5 | 0.02095 rad | 0.340 m |

The animation shows one rollout per controller. The table averages across training seeds, using only rollouts that completed 1,000 steps from the same initial state. **Discrete PPO reduced mean tilt by 21% compared with discrete ARS, while using 34% more peak displacement.** Both scored 1,000 in every one of these rollouts. [Compare the cart paths](docs/trained-paths.png).

## How quickly does each method learn?

ARS compares small changes to the weights of a linear policy using the undiscounted return of each episode. It uses four weights for continuous control or 24 for discrete control. PPO computes discounted returns from each step onward with γ = 0.99 to train a neural policy and a separate value function. The KL penalty limits policy changes without changing the environment reward.

In the original five-seed benchmark, **discrete ARS reached full return before discrete PPO on every matched seed**. The third of five seeds reached it at 22,838 versus 49,152 training steps, about 54% fewer. Both methods use deterministic actions for evaluation and report the mean undiscounted return over five episodes.

![Individual training runs and median evaluation returns for the four baseline controllers](docs/learning-curves.png)

## Does the policy still work at the end?

The chart shows the final evaluation for every training seed. Orange cells reached 1,000 at an earlier evaluation and then finished below it. The PPO comparison changes only the weight λ of the KL penalty, which discourages large policy changes.

![Final scores for all 30 runs. Without the KL penalty, all five continuous PPO runs reached 1,000 but ended below it](docs/checkpoint-outcomes.svg)

**Continuous PPO without the penalty reached 1,000 on all five seeds and finished there on none.** Seed 0 first reached 1,000 at step 12,288 and finished at 74. With the penalty, three of five seeds reached 1,000 and all three ended there.

Training continues after the first perfect score. Without the penalty, continuous PPO’s [mean estimated KL divergence](docs/experiments.md#removing-the-ppo-penalty) rose from 0.00546 to 0.95710, about 175×. Larger changes in action probabilities during later updates could undo a balancing strategy that already worked.

These figures use the original Apple Silicon runs. On Linux, one of the five unpenalized continuous PPO runs still scored 1,000 at the end. The penalty improved mean final return on both systems. [Compare both runs and their limitations](docs/experiments.md#replication-on-linux).

## Run locally

From the repository root, inspect the archived data using just Python 3.10+ and the standard library.

```bash
python analyze.py
```

For a short CPU run, install the dependencies in a virtual environment. The following commands train all six configurations with one seed, then reload the continuous ARS controller and verify its saved trajectory.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python benchmark.py --seeds 0 --steps 2048 --workers 1 --out artifacts/smoke
python replay.py artifacts/smoke/seeds/seed0/ars_continuous
```

Run `python benchmark.py` for all 30 trials. See the [reproduction guide](docs/reproducing.md) for tests, individual training commands and figure generation.

## Project background

This project grew out of Cornell CS 4789/5789. The course provided the environment wrapper, training scaffolding, visualization utilities and initial tests. I implemented the [ARS policy and search update](pendulum_rl/ars.py) and [PPO distributions, returns and optimization](pendulum_rl/ppo.py), then compared the controllers in a [multi-seed benchmark](benchmark.py) with a KL penalty ablation.
