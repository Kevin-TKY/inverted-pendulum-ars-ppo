# Benchmark results and evaluation protocol

[Overview](../README.md) · [Algorithms](methods.md) · [Run the experiments](reproducing.md) · [Analysis notebook](../analysis.ipynb)

## What counts as success?

The [original CSV](results.csv) contains six configurations × five training seeds (0–4). Each run targets 100,000 environment transitions and finishes the current update. An ARS update collects 16 complete perturbation episodes, so its length varies. PPO completes 49 batches of 2,048 steps, or 100,352 transitions. Evaluation steps are excluded from both budgets.

Three measurements answer different questions.

| Measurement | Definition |
| --- | --- |
| First hit | First logged evaluation with a mean return of 1,000 over five episodes |
| Final score | Mean return at the last update, using the same five resets |
| Motion | A separate rollout of the final controller from reset seed 12345 |

Evaluations use deterministic actions and reset seeds 10000 + training seed through 10004 + training seed. The sets overlap across runs. Every controller is evaluated at initialization and after each update. First-hit times depend on that cadence. They are upper bounds on when the policy might first have become capable of balancing.

The code uses the training simulator for evaluation. Resetting it to fixed seeds also affects subsequent training resets. PPO starts a fresh episode at each batch boundary. This protocol keeps the saved runs comparable and limits what they establish about unseen starting states.

## Learning speed and reliability

The table below and the plots on this page use the original Apple Silicon measurements unless labeled otherwise. For five seeds, the time to 50% success is the third earliest first hit. A seed that never succeeds stays in the denominator. The range covers successful runs only.

| Controller | Ever at 1,000 | First-hit range | Third hit | Mean final score | Median training time |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Continuous ARS | 3/5 | 4,693–14,119 | 14,119 | 663.1 | 1.79 s |
| Discrete ARS | 5/5 | 3,841–33,684 | 22,838 | 1,000 | 2.13 s |
| Continuous PPO | 3/5 | 32,768–88,064 | 88,064 | 812.3 | 15.14 s |
| Discrete PPO | 5/5 | 40,960–61,440 | 49,152 | 1,000 | 18.19 s |

Continuous ARS reached full return after just 4,693 training steps on seed 2. Seeds 1 and 3 ended at 184.6 and 130.8. On discrete actions, ARS took fewer steps to first success than PPO on all five matched seeds. Wall time includes evaluations and excludes figure generation. The original machine ran three workers with one PyTorch thread each.

![Five training curves per baseline and their pointwise medians](learning-curves.png)

## What equal returns conceal

The [animation](controllers.gif) uses the lowest-numbered seed with a perfect final evaluation for each baseline. This selection illustrates how successful policies move. It cannot estimate reliability. The [per-seed plot](seed-metrics.png) includes failures as well.

For a fair duration comparison, retain only trajectories with 1,000 transitions on reset 12345. For each trajectory, average the absolute angle and take the largest absolute cart position over its 1,001 observations, including the initial state. Average these two statistics separately across the retained seeds.

| Controller and phase portrait | Training seed in the animation | Full trajectories | Mean absolute tilt | Average peak displacement |
| :--- | ---: | ---: | ---: | ---: |
| [Continuous ARS](ars-continuous.png) | 0 | 3/5 | 0.00174 rad | 0.087 m |
| [Discrete ARS](ars-discrete.png) | 0 | 5/5 | 0.02659 rad | 0.254 m |
| [Continuous PPO](ppo-continuous.png) | 2 | 3/5 | 0.00183 rad | 0.454 m |
| [Discrete PPO](ppo-discrete.png) | 0 | 5/5 | 0.02095 rad | 0.340 m |

The continuous controllers have similar mean tilt on their completed trajectories, but the continuous PPO cart reaches a larger displacement from the center. Conditioning on successful duration excludes two seeds in each continuous baseline. Peak displacement measures the largest excursion from the center. A cart that repeatedly travels back and forth can have a small peak displacement.

![Cart and pole positions over the same 40-second interval](trained-paths.png)

## Removing the PPO penalty

Each pair uses the same training seed and hyperparameters except for the fixed KL coefficient λ. The [loss definition](methods.md#the-fixed-kl-penalty) explains how λ affects the update.

| PPO actions | λ | Ever at 1,000 | Ended at 1,000 | Mean final score | Mean approximate KL |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Continuous | 1 | 3/5 | 3/5 | 812.3 | 0.00546 |
| Continuous | 0 | 5/5 | 0/5 | 56.5 | 0.95710 |
| Discrete | 1 | 5/5 | 5/5 | 1,000 | 0.00506 |
| Discrete | 0 | 5/5 | 3/5 | 743.9 | 0.20064 |

With λ = 0, the mean approximate KL increased by about 175× for continuous actions and 40× for discrete actions. These means cover all 49 updates per seed, excluding initialization. Large changes coincided with lower final scores. Five seeds and two penalty settings cannot establish an optimal coefficient.

![PPO evaluation return and approximate KL with and without the penalty. Lines show medians, shaded bands show the middle 50 percent, and KL uses a log axis](kl-ablation.png)

| Diagnostics | With penalty | Without penalty |
| --- | --- | --- |
| Continuous, seed 2 | [λ = 1](diagnostics-continuous.png) | [λ = 0](diagnostics-continuous-no-kl.png) |
| Discrete, seed 0 | [λ = 1](diagnostics-discrete.png) | [λ = 0](diagnostics-discrete-no-kl.png) |

## Replication on Linux

The [original measurements](results.csv) came from Apple Silicon using Python 3.15.0, NumPy 2.5.5, PyTorch 2.16.0, Gymnasium 1.4.0 and MuJoCo 4.2.0. The [Linux replication](replication-linux.csv) used the [original implementation](https://github.com/Kevin-TKY/inverted-pendulum-ars-ppo/tree/34f7b28089f99e2b6937146e0af471c1a7d06a14) on x86-64 with Python 3.12.16, NumPy 2.5.5, PyTorch 2.16.0+cpu, Gymnasium 1.4.0 and MuJoCo 4.2.0. It used five workers and one PyTorch thread per worker. Other CPU workloads ran concurrently, so the recorded Linux times should be used only as execution logs.

| Controller | Perfect finals, original | Perfect finals, Linux | Mean final, original | Mean final, Linux |
| :--- | ---: | ---: | ---: | ---: |
| Continuous ARS | 3/5 | 3/5 | 663.1 | 663.7 |
| Discrete ARS | 5/5 | 5/5 | 1,000 | 1,000 |
| Continuous PPO, λ = 1 | 3/5 | 4/5 | 812.3 | 858.6 |
| Continuous PPO, λ = 0 | 0/5 | 1/5 | 56.5 | 251.5 |
| Discrete PPO, λ = 1 | 5/5 | 5/5 | 1,000 | 1,000 |
| Discrete PPO, λ = 0 | 3/5 | 4/5 | 743.9 | 805.5 |

**The direction of the comparison held across both runs.** With discrete actions, ARS reached 1,000 earlier than penalized PPO on all five matched seeds in each environment. On Linux the third hits were 32,290 and 45,056 steps, a 28% reduction compared with 54% in the original run. In both environments, the discrete PPO controller kept the pole closer to upright on average but used more rail.

**The exact failure counts changed.** Continuous PPO without the penalty reached full return on all five seeds in both environments. On Linux one run still scored 1,000 at the end. The other four ended below 140. Keeping the KL penalty improved the mean final score in both action spaces on each system.

These repeats use the same seed values. They do not double the number of independent seeds or isolate a hardware effect. Training, numerical libraries and simulator trajectories can all contribute to differences. The experiment covers near-upright initial conditions on one simulated plant, without external disturbances or physical hardware.
