"""Augmented Random Search with a linear (deterministic) policy."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pa4.rollout import CsvLogger, collect_episode, evaluate


@dataclass
class ARSConfig:
    n_delta: int = 8
    n_top: int = 4
    delta_std: float = 0.05
    lr: float = 0.02
    n_eval: int = 5
    seed: int = 0


class RunningNorm:
    def __init__(self, dim: int):
        self.mean = np.zeros(dim, dtype=np.float64)
        self.square_mean = np.ones(dim, dtype=np.float64)
        self.count = 1e-4

    def update(self, x: np.ndarray):
        x = np.asarray(x, dtype=np.float64)
        if x.ndim == 1:
            x = x[None, :]
        n = x.shape[0]
        self.count += n
        self.mean += (x.mean(axis=0) - self.mean) * n / self.count
        self.square_mean += (np.square(x).mean(axis=0) - self.square_mean) * n / self.count

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        std = np.sqrt(np.maximum(self.square_mean - np.square(self.mean), 1e-6))
        return (np.asarray(obs, dtype=np.float64) - self.mean) / std


class LinearPolicy:
    """a = a_max * tanh(W s)  or  argmax(W s) if discrete (s is running-normalized)."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        *,
        discrete: bool,
        action_low: np.ndarray | None = None,
        action_high: np.ndarray | None = None,
    ):
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.discrete = discrete
        self.action_low = action_low
        self.action_high = action_high
        self.W = np.zeros((act_dim, obs_dim), dtype=np.float64)
        self.norm = RunningNorm(obs_dim)

    def act(self, obs) -> np.ndarray | int:
        # TODO 1 start
        scores = self.W @ self.norm(obs)
        if self.discrete:
            return int(np.argmax(scores))
        return (self.action_high * np.tanh(scores)).astype(np.float32)
        # TODO 1 end

    def get_weights(self) -> np.ndarray:
        return self.W.copy()

    def set_weights(self, W: np.ndarray):
        self.W = np.asarray(W, dtype=np.float64).reshape(self.W.shape)


def _episode_return(env, policy: LinearPolicy, W: np.ndarray, seed: int | None) -> tuple[float, int]:
    old = policy.get_weights()
    policy.set_weights(W)
    ep = collect_episode(env, policy.act, seed=seed, render=False)
    policy.norm.update(ep.observations)
    policy.set_weights(old)
    return ep.return_, ep.length


def train_ars(
    env,
    policy: LinearPolicy,
    total_timesteps: int,
    cfg: ARSConfig,
    log_path: str,
    on_iteration=None,
) -> LinearPolicy:
    """`on_iteration(timesteps, act_fn)` is called after every update (and at step 0)."""
    rng = np.random.default_rng(cfg.seed)
    logger = CsvLogger(
        log_path,
        ["timesteps", "iteration", "mean_return", "std_return"],
    )
    timesteps = 0
    iteration = 0
    mean_r, std_r = evaluate(env, policy.act, cfg.n_eval, seed=cfg.seed + 10_000)
    logger.log(timesteps=timesteps, iteration=iteration, mean_return=mean_r, std_return=std_r)
    print(f"[ARS] iter={iteration:4d} steps={timesteps:7d} eval={mean_r:.1f}±{std_r:.1f}")
    if on_iteration is not None:
        on_iteration(timesteps, policy.act)

    while timesteps < total_timesteps:
        W = policy.get_weights()
        # TODO 2 start
        directions = rng.standard_normal((cfg.n_delta, *W.shape))
        # TODO 2 end

        # TODO 3 start
        positive = np.empty(cfg.n_delta)
        negative = np.empty(cfg.n_delta)
        for i, direction in enumerate(directions):
            perturbation = cfg.delta_std * direction
            positive[i], pos_steps = _episode_return(env, policy, W + perturbation, seed=None)
            negative[i], neg_steps = _episode_return(env, policy, W - perturbation, seed=None)
            timesteps += pos_steps + neg_steps
        # TODO 3 end

        # TODO 4 start
        scores = np.maximum(positive, negative)
        top = np.argsort(scores)[-cfg.n_top:]
        sigma = np.std([positive[top], negative[top]]) + 1e-8
        # TODO 4 end

        # TODO 5 start
        differences = positive[top] - negative[top]
        update = (differences[:, None, None] * directions[top]).sum(axis=0)
        policy.set_weights(W + cfg.lr / (cfg.n_top * sigma) * update)
        # TODO 5 end

        iteration += 1
        mean_r, std_r = evaluate(env, policy.act, cfg.n_eval, seed=cfg.seed + 10_000)
        logger.log(
            timesteps=timesteps,
            iteration=iteration,
            mean_return=mean_r,
            std_return=std_r,
        )
        print(f"[ARS] iter={iteration:4d} steps={timesteps:7d} eval={mean_r:.1f}±{std_r:.1f}")
        if on_iteration is not None:
            on_iteration(timesteps, policy.act)

    logger.close()
    return policy


def policy_from_env(env, discrete: bool) -> LinearPolicy:
    obs_dim = int(np.prod(env.observation_space.shape))
    if discrete:
        act_dim = int(env.action_space.n)
        return LinearPolicy(obs_dim, act_dim, discrete=True)
    act_dim = int(np.prod(env.action_space.shape))
    return LinearPolicy(
        obs_dim,
        act_dim,
        discrete=False,
        action_low=np.asarray(env.action_space.low, dtype=np.float32),
        action_high=np.asarray(env.action_space.high, dtype=np.float32),
    )
