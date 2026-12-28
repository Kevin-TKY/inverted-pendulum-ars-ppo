# Inverted pendulum control · ARS vs. PPO

**Can four weights keep a pole upright for 40 seconds?** Yes, but not on every training run. In this MuJoCo benchmark, a four-weight continuous ARS controller solved the task on 3 of 5 seeds. Its 24-weight counterpart, which chooses among six fixed forces, succeeded on all 5 but produced larger oscillations.

![Four trained policies balancing from the same initial state, with their pole angles plotted below.](./docs/controllers.gif)

*All four policies score 1,000. Watch how far the third cart travels and how often the second and fourth poles change direction.* [Cart paths](./docs/trained-paths.png) · [All 30 runs](./docs/results.csv)

This project implements **Augmented Random Search (ARS)** in NumPy and **KL-penalized Proximal Policy Optimization (PPO)** in PyTorch, without an RL training library. The comparison separates three questions: how quickly a policy learns, whether it keeps what it learned, and how well it balances.

## Run the experiments

Use Python 3.10+ from the repository root. The following commands are for macOS or Linux. The benchmark runs on CPU without a display or OpenGL context.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python test.py
```

The [test suite](./test.py) covers the update equations, episode boundaries, gradient clipping and four short MuJoCo runs. All **21 checks** passed.

### Reproduce the benchmark

```bash
python benchmark.py
python make_figures.py --out artifacts/benchmark
```

The [runner](./benchmark.py) trains four baseline configurations and two PPO variants without the KL penalty on seeds 0–4. Each run targets 100,000 environment steps and finishes its last update. Evaluation does not count toward the budget. The runner seeds NumPy's minibatch shuffle as well as the policy and environment.

Start with `artifacts/benchmark/results.csv` for per-run numbers. The [figure generator](./make_figures.py) reads recorded trajectories and training logs to produce learning curves, a summary table, cart paths and the side-by-side animation. For a short pipeline check, use `python benchmark.py --seeds 0 --steps 4096 --workers 1 --out artifacts/smoke`.

<details>
<summary>Train a single controller with MuJoCo video</summary>

```bash
python train.py --algo ars --steps 100000 --seed 0
python train.py --algo ppo --discrete --steps 100000 --seed 0
```

[train.py](./train.py) saves weights, plots and GIFs under `artifacts/seeds/seed0/<algorithm>_<space>/`. Open `before_after.gif` first. Omit `--discrete` for continuous forces or set `--kl-lambda 0` for unpenalized PPO. This path renders frames and needs OpenGL. On headless Linux with EGL installed, set `export MUJOCO_GL=egl`. The [notebook](./PA4_student.ipynb) provides an interactive walkthrough.

</details>

## What the experiments show

### 1. Learning speed and reliability

**Discrete ARS reached full return sooner than discrete PPO on all five matched seeds.** The median was 22,838 versus 49,152 training steps, about 54% fewer. Both finished at full return on every seed.

| Controller | Reached 1,000 | First hit: min–max steps | Median steps to 1,000 | Mean final return | Median runtime |
| --- | ---: | ---: | ---: | ---: | ---: |
| ARS · continuous | 3/5 | 4,693–14,119 | 14,119 | 663.1 | 1.79 s |
| ARS · discrete | 5/5 | 3,841–33,684 | 22,838 | 1,000 | 2.13 s |
| PPO · continuous | 3/5 | 32,768–88,064 | 88,064 | 812.3 | 15.14 s |
| PPO · discrete | 5/5 | 40,960–61,440 | 49,152 | 1,000 | 18.19 s |

A **hit** requires an average return of 1,000 across five deterministic evaluation episodes. The range covers hits only. The median is the step at which the **third of five** seeds first succeeded, so failed runs do not disappear from the comparison. Runtime covers the full training loop, including evaluations but excluding visualization.

![Evaluation return by training step. Thin lines show each seed and bold lines show the median.](./docs/learning-curves.png)

Seed 0 alone would make continuous ARS look like an easy choice: it solved the task in 14,119 steps. Seeds 1 and 3 finished at just 184.6 and 130.8. This was the largest spread in final return. One possible explanation is that a small change to near-zero linear weights can switch a discrete action to a strong push, while the continuous output initially remains small.

Discretization improved reliability for both algorithms, but the speed trade-off differed. ARS reached its third success sooner with continuous forces; PPO did so sooner with discrete forces. By wall-clock time, ARS finished the training budget about **8.5× faster** than PPO in both action spaces.

### 2. What a perfect score hides

To compare equal durations, the table below uses only trained rollouts lasting all 1,000 steps, with the same reset seed (12345). Each row averages the per-rollout measurements. The [per-seed plots](./docs/seed-metrics.png) and [CSV](./docs/results.csv) also include the shorter failures.

| Controller | Full rollouts | Mean absolute pole angle | Peak distance from rail center |
| --- | ---: | ---: | ---: |
| [ARS · continuous](./docs/ars-continuous.png) | 3/5 | 0.00174 rad | 0.087 m |
| [ARS · discrete](./docs/ars-discrete.png) | 5/5 | 0.02659 rad | 0.254 m |
| [PPO · continuous](./docs/ppo-continuous.png) | 3/5 | 0.00183 rad | 0.454 m |
| [PPO · discrete](./docs/ppo-discrete.png) | 5/5 | 0.02095 rad | 0.340 m |

The linked phase portraits show continuous control settling near the origin while discrete control repeatedly crosses it. With no zero-force action, the cart must keep pushing even near equilibrium. Among the two reliable discrete policies, PPO reduced mean tilt by **21%** relative to ARS but needed **34%** more peak displacement.

For a short rail, I would first test a successful continuous ARS policy under disturbances. Its completed rollouts used the least rail, but two failed training seeds make validation essential. The animation uses the lowest seed finishing at 1,000 for each controller: 0, 0, 2 and 0 respectively. It illustrates successful behavior, not the success rate.

### 3. Does PPO need the KL penalty?

**Without the penalty, all five continuous PPO runs hit 1,000, but none finished there.** Seed 0 reached 1,000 after just 12,288 steps and finished at 74. A benchmark based on the best checkpoint alone would miss that collapse.

| PPO actions | KL weight | Ever at 1,000 | Ended at 1,000 | Mean final return | Mean approximate KL |
| --- | ---: | ---: | ---: | ---: | ---: |
| Continuous | 1 | 3/5 | 3/5 | 812.3 | 0.00546 |
| Continuous | 0 | 5/5 | 0/5 | 56.5 | 0.95710 |
| Discrete | 1 | 5/5 | 5/5 | 1,000 | 0.00506 |
| Discrete | 0 | 5/5 | 3/5 | 743.9 | 0.20064 |

![Median PPO return and approximate KL with and without the penalty. Shading spans the middle 50% of seeds.](./docs/kl-ablation.png)

The lower panels use a log scale. Removing the penalty increased mean approximate KL by about **175×** for continuous actions and **40×** for discrete actions. These means cover all 49 updates per seed, excluding initialization. The larger policy changes coincided with less stable returns.

<details>
<summary>Diagnostics and measurement notes</summary>

- Continuous PPO, seed 2: [λ = 1](./docs/diagnostics-continuous.png) · [λ = 0](./docs/diagnostics-continuous-no-kl.png)
- Discrete PPO, seed 0: [λ = 1](./docs/diagnostics-discrete.png) · [λ = 0](./docs/diagnostics-discrete-no-kl.png)
- The benchmark ran on an Apple Silicon CPU with three concurrent workers and one PyTorch thread per worker. Python 3.15.0, NumPy 2.5.5, PyTorch 2.16.0, Gymnasium 1.4.0, MuJoCo 4.2.0.
- Five seeds reveal sensitivity to initialization, not a universal ranking. Evaluation uses fixed resets within each run. The separate trajectory test uses just one initial state. Hardware, library versions and CPU load can affect results and timings.

</details>

## How the controllers work

### The control problem

The [environment](./env.py) starts the pole nearly upright. Every 0.04 seconds the policy observes cart position, pole angle, and their velocities, then pushes the cart. The objective is to **maintain balance**, not swing the pole up. A tilt beyond 0.2 radians ends the episode. Surviving 1,000 steps earns the maximum undiscounted return and corresponds to 40 seconds.

A continuous controller can choose any force in $[-3,3]$ N. The discrete controller chooses from $\{-3,-1.8,-0.6,0.6,1.8,3\}$ N. The reward counts survival, so it does not directly penalize oscillations or cart drift.

### ARS: search in parameter space

[ARS](./ars.py) standardizes each state coordinate using running statistics. Its linear policy applies $3\tanh(W\tilde{s})$ for continuous control or selects the largest component of $W\tilde{s}$ for discrete control. That takes **4 or 24 weights**, respectively.

Each update tests eight Gaussian directions $v_i$ in both signs, evaluating $W\pm0.05v_i$ for one episode each. Weighting directions by their return differences gives a two-sided estimate of the gradient of a Gaussian-smoothed objective. ARS modifies this estimate by keeping the four directions with the highest $\max(R_i^+,R_i^-)$ and scaling the update:

$$
W \leftarrow W + \frac{\alpha}{k(\sigma_R+\epsilon)}
\sum_{i\in\mathrm{top}} (R_i^+-R_i^-)\,v_i .
$$

Here $k=4$, $\alpha=0.02$, and $\sigma_R$ is the standard deviation of the eight retained returns. Scaling by their spread makes the step less sensitive to reward magnitude.

### PPO: learn from individual actions

[PPO](./ppo.py) uses separate policy and value networks, each with two 64-unit tanh layers. The policy samples from a categorical distribution for discrete actions or a Gaussian with learned, state-independent log standard deviation for continuous actions. Evaluation uses the most likely action or the clipped mean.

The value network learns the expected discounted return by minimizing squared error. With a zero baseline, even predictable rewards contribute to gradient noise. Subtracting a good state-dependent prediction reduces that noise:

$$
G_t=r_t+0.99(1-d_t)G_{t+1}, \qquad A_t=G_t-V_\psi(s_t).
$$

At an episode boundary, $d_t=1$ stops future rewards from leaking across resets. If a batch ends mid-episode, the final value prediction supplies the missing continuation. PPO normalizes the advantages and treats them as fixed during optimization.

This implementation uses a **KL penalty rather than ratio clipping**. Let $\ell_t=\log\pi_\theta(a_t\mid s_t)$ and $w_t=\exp(\ell_t-\ell_t^{\mathrm{old}})$. The minimized loss is

$$
L=-\mathbb{E}[w_t\hat A_t+\lambda\ell_t]
+\frac{c_v}{2}\mathbb{E}[(G_t-V_\psi(s_t))^2]
-c_H\mathbb{E}[H(\pi_\theta(\cdot\mid s_t))].
$$

The ratio reweights actions sampled by the old policy. Averaged under the old policy, $-\ell_t$ equals the forward KL divergence from old to new plus a constant. Penalizing it discourages large changes while reusing the same observations. The plots track the sample estimate $\mathbb{E}[(w_t-1)-\log w_t]$.

The defaults are $\lambda=1$, $c_v=0.5$, and $c_H=0$. Each 2,048-step batch gets 10 passes of 64-sample minibatches using Adam at $3\times10^{-4}$, with gradient norm capped at 0.5.

## Further reading

- Mania, Guy & Recht (2018). [Simple Random Search Provides a Competitive Approach to Reinforcement Learning](https://arxiv.org/abs/1803.07055).
- Schulman et al. (2017). [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347).
