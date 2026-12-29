# Inverted Pendulum Control with ARS and PPO

English · [繁體中文](README.zh-Hant.md) · [日本語](README.ja.md)

**All four controllers score 1,000. Why do the carts and poles move so differently?**

ARS and PPO use the same scoring rule. The pole starts nearly upright. Every 0.04 seconds, the controller sends a command to the cart. A step earns one point if the pole ends the step within 0.2 radians (about 11.5°) of vertical and all state values are finite. Otherwise, the step earns zero and the episode ends immediately. **Balancing for 1,000 steps (40 seconds) earns a perfect score.**

![Four controllers start from the same state. The top row shows cart and pole motion, and the bottom row tracks pole angle over time.](docs/controllers.gif)

*The animation shows all 40 seconds at 5× speed. All four controllers start from the same state. For each controller, I chose the lowest-numbered training seed with a perfect final evaluation. [See the selected seeds](docs/experiments.md#what-equal-returns-conceal).*

I used NumPy to implement **Augmented Random Search (ARS)** and PyTorch to implement **Proximal Policy Optimization (PPO)** with an Actor-Critic architecture and a KL penalty. Across 30 training runs in MuJoCo, I compared how the controllers balance the pole at a perfect score, how quickly they first reach 1,000 points and whether they still score 1,000 at the end.

[Explore the notebook](analysis.ipynb) · [All 30 runs](docs/results.csv) · [Methods](docs/methods.md) · [Run locally](#run-locally)

## What a perfect score hides

| Controller | 1,000-step rollouts | Mean absolute tilt | Mean peak cart displacement |
| :--- | ---: | ---: | ---: |
| Continuous ARS | 3/5 | 0.00174 rad | 0.087 m |
| Discrete ARS | 5/5 | 0.02659 rad | 0.254 m |
| Continuous PPO | 3/5 | 0.00183 rad | 0.454 m |
| Discrete PPO | 5/5 | 0.02095 rad | 0.340 m |

*I trained each controller with five seeds and tested all policies from the same initial state. The averages include only rollouts that completed all 1,000 steps.*

The six discrete commands exclude zero, making fine adjustments harder near equilibrium. The pole oscillated more under discrete control. Mean absolute tilt was about **15 times** as large as under continuous control for ARS and **11 times** as large for PPO.

The two continuous controllers kept the pole at similar mean absolute angles, yet PPO’s mean peak cart displacement was **5.2 times** that of ARS in these runs. With the pole upright and the system nearly at rest, we can approximate the control command $u$ as a linear function of cart position $x$ near the center of the rail. For a nonzero position gain $k_x$, setting the equilibrium command to zero gives

```math
u(x) \approx k_x x + b \quad \Rightarrow \quad x_{\mathrm{eq}} \approx -\frac{b}{k_x}
```

For the same nonzero output offset $b$, a policy with lower position sensitivity $|k_x|$ needs a larger displacement to cancel that offset. This may explain why the PPO cart settled farther from the center for some training seeds.

![Cart and pole positions over 40 seconds. The continuous PPO cart moves left while the pole stays nearly vertical.](docs/trained-paths.png)

## How quickly does each method learn?

ARS compares small changes to the weights of a linear policy using the undiscounted return of each episode. It uses four weights for continuous control or 24 for discrete control. PPO computes discounted returns from each step onward with γ = 0.99 to train a neural policy and a separate value function. The KL penalty limits policy changes without changing the environment reward.

Both methods use deterministic actions during evaluation. Each score is the mean undiscounted return over five episodes, so all five must last 1,000 steps for a perfect score.

**Discrete ARS reached 1,000 before discrete PPO on all five matched seeds.** Three of the five ARS runs had reached that mark by 22,838 training steps. PPO needed 49,152 steps to reach the same milestone. ARS used about 54% fewer steps.

![Individual training runs and median evaluation returns for the four baseline controllers](docs/learning-curves.png)

## Do the controllers still score 1,000 at the end?

Training continues after the first perfect score. To test how later updates affect PPO, I varied only the weight λ of the KL penalty. The chart shows the final evaluation for all 30 runs. Orange marks runs that reached 1,000 earlier but finished below it.

![Final scores for all 30 runs. Without the KL penalty, all five continuous PPO runs reached 1,000 but ended below it](docs/checkpoint-outcomes.svg)

**Continuous PPO without the penalty reached 1,000 on all five seeds and finished there on none.** Seed 0 first reached 1,000 at step 12,288 and finished at 74. With the penalty, three of five seeds reached 1,000 and all three ended there.

Without the penalty, continuous PPO’s [mean estimated KL divergence](docs/experiments.md#removing-the-ppo-penalty) rose from 0.00546 to 0.95710, about 175 times the original value. Larger shifts in the action distribution during later updates could disrupt a balancing strategy that already worked.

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
