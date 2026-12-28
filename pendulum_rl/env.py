"""Inverted pendulum env helpers (continuous and discrete actuator commands)."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium.spaces import Discrete

ENV_ID = "InvertedPendulum-v5"
# MuJoCo pole capsule half-length is 0.3, hinge-to-tip is 0.6.
POLE_LENGTH = 0.6
DT = 0.04  # seconds per env step (timestep 0.02 * frame_skip 2)
PHI_LIMIT = 0.2  # episode terminates when |phi| > this (rad)
RAIL_LIMIT = 1.0  # cart slider range is [-1, 1] m


class DiscreteActionWrapper(gym.ActionWrapper):
    """Map Discrete(K) to evenly spaced actuator commands in the base Box space."""

    def __init__(self, env: gym.Env, n_actions: int = 6):
        super().__init__(env)
        if n_actions < 2:
            raise ValueError("n_actions must be >= 2")
        low = float(env.action_space.low.flat[0])
        high = float(env.action_space.high.flat[0])
        self.bins = np.linspace(low, high, n_actions, dtype=np.float32)
        self.action_space = Discrete(n_actions)

    def action(self, action):
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid discrete action: {action}")
        command = self.bins[int(action)]
        return np.array([command], dtype=np.float32)


def make_env(
    discrete: bool = False,
    n_actions: int = 6,
    reset_noise_scale: float = 0.01,
    render_mode: str | None = None,
    seed: int | None = None,
) -> gym.Env:
    env = gym.make(
        ENV_ID,
        reset_noise_scale=reset_noise_scale,
        render_mode=render_mode,
    )
    if discrete:
        env = DiscreteActionWrapper(env, n_actions=n_actions)
    if seed is not None:
        env.reset(seed=seed)
    return env


def kinematics_from_obs(obs: np.ndarray) -> tuple[float, float, float, float]:
    """Cart x, pole angle, pole-tip (x, z) in the MuJoCo vertical plane."""
    x = float(obs[0])
    phi = float(obs[1])
    tip_x = x + POLE_LENGTH * np.sin(phi)
    tip_z = POLE_LENGTH * np.cos(phi)
    return x, phi, tip_x, tip_z
