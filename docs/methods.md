# How the controllers learn

[Overview](../README.md) · [Results and protocol](experiments.md) · [Reproduction](reproducing.md)

## The task

The [environment](../pendulum_rl/env.py) wraps Gymnasium's `InvertedPendulum-v5`. The pole starts near vertical. At each 0.04-second step the controller observes cart position, pole angle and both velocities. Its single actuator moves the cart horizontally.

| Action space | Command sent to the MuJoCo actuator |
| --- | --- |
| Continuous | A scalar in [−3, 3] |
| Discrete | One of −3, −1.8, −0.6, +0.6, +1.8, +3 |

These are actuator commands. The slider motor in the benchmark model has gear 100. The six-bin discretization excludes a neutral command, so near equilibrium even the smallest available input moves the cart.

The agent gets one point for each healthy step. An absolute angle above 0.2 radians or a nonfinite state ends the episode with zero reward on that transition. Gymnasium truncates a surviving episode at 1,000 steps (40 simulated seconds). The reward places no direct cost on small oscillations, actuator effort or cart displacement.

## Augmented Random Search

[ARS](../pendulum_rl/ars.py) optimizes a linear policy using complete episodes. Running estimates of the mean and second moment standardize each observation. A variance floor of 0.000001 keeps the scale finite. The policy has no bias.

```math
z=W\tilde{s}
```

For continuous control, the single output passes through a scaled tanh. For discrete control, the largest of six scores selects a command. This gives four or 24 learned weights, respectively, plus the normalizer state.

```math
u=3\tanh(z_1), \qquad j=\arg\max_i z_i
```

Each iteration samples eight independent standard Gaussian directions. For each direction, the agent collects one episode at each of two perturbed parameter values.

```math
W_i^{+}=W+0.05v_i,\qquad W_i^{-}=W-0.05v_i
```

Rank each pair by its higher return and keep the four best directions in the set B. Let σ be the population standard deviation of the eight retained returns. The difference in returns determines the sign and strength of each contribution.

```math
W \leftarrow W+\frac{0.02}{4(\sigma+10^{-8})}
\sum_{i\in B}(R_i^{+}-R_i^{-})v_i
```

The normalizer updates after each perturbation episode, including the final observation. The positive and negative trials use successive resets, so their starting states and normalization statistics can differ. Greedy evaluations leave the normalizer unchanged.

## Proximal Policy Optimization

[PPO](../pendulum_rl/ppo.py) uses a fixed KL penalty. It leaves the importance ratio unclipped. The policy and value networks each have two 64-unit tanh hidden layers with separate parameters.

- For discrete actions, the policy outputs categorical logits. Evaluation takes the highest-probability action.
- For continuous actions, the policy outputs a Gaussian mean with a learned, state-independent log standard deviation. Training stores the raw sample and its log probability, then clips the command sent to the simulator. Evaluation uses the clipped mean.

### Returns and advantages

Each update collects 2,048 transitions. Let d be 1 at termination or time-limit truncation and 0 otherwise. The return recursion stops at either boundary. If a batch ends inside an episode, the value prediction at the next observation bootstraps the remaining return.

```math
G_t=r_t+0.99(1-d_t)G_{t+1}
```

```math
A_t=G_t-V_{\mathrm{old}}(s_t)
```

The implementation standardizes advantages over the entire batch and holds them fixed during optimization. After an update, evaluation resets the simulator. The next training batch starts a fresh episode.

### The fixed KL penalty

The log probability of the recorded action under the updated policy is ℓ. The importance ratio compares it with the log probability stored when the action was sampled.

```math
\ell_t=\log \pi_\theta(a_t\mid s_t), \qquad
w_t=\exp(\ell_t-\ell_t^{\mathrm{old}})
```

The actor minimizes the following minibatch loss.

```math
L_{\pi}=-\mathbb{E}\left[w_t\hat{A}_t+\lambda\ell_t\right]
```

Under the old action distribution, the expectation of the negative new log probability equals the forward KL divergence from the old policy to the new policy plus the old policy's entropy. The entropy of the old policy is constant during optimization. Setting λ to zero removes this penalty while retaining the importance ratio and gradient clipping.

With the default entropy coefficient set to zero, the total loss adds a squared-error baseline term with coefficient 0.5.

```math
L=L_{\pi}+\frac{0.5}{2}\mathbb{E}\left[(G_t-V_\psi(s_t))^2\right]
```

Adam uses a learning rate of 0.0003. Ten passes over 64-sample minibatches give 320 optimizer steps per batch. The combined gradient norm is capped at 0.5.

### Interpreting the logged KL

```math
\widehat{D}=\mathbb{E}\left[(w_t-1)-\log w_t\right]
```

The logger averages this estimate over minibatches as the policy changes. It measures drift during optimization, which can differ from the exact divergence between the first and last networks. For continuous control the measurement is on the original Gaussian samples, before actuator clipping.

## References

- Mania, Guy and Recht (2018). [Simple Random Search Provides a Competitive Approach to Reinforcement Learning](https://arxiv.org/abs/1803.07055).
- Schulman et al. (2017). [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347).
