"""Episode collection and CSV logging."""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .env import kinematics_from_obs


@dataclass
class Episode:
    observations: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    cart_x: np.ndarray
    phi: np.ndarray
    tip_x: np.ndarray
    tip_z: np.ndarray
    frames: list[np.ndarray] = field(default_factory=list)

    @property
    def return_(self) -> float:
        return float(self.rewards.sum())

    @property
    def length(self) -> int:
        return len(self.rewards)

    def save(self, path: str | Path):
        """Save the observations and rewards needed to redraw trajectories."""
        np.savez_compressed(path, observations=self.observations, rewards=self.rewards)

    @classmethod
    def load(cls, path: str | Path) -> Episode:
        with np.load(path, allow_pickle=False) as data:
            return episode_from_observations(data["observations"], data["rewards"])


def episode_from_observations(observations: np.ndarray, rewards: np.ndarray) -> Episode:
    kin = np.array([kinematics_from_obs(o) for o in observations])
    return Episode(
        observations=observations,
        actions=np.array([], dtype=object),
        rewards=rewards,
        cart_x=kin[:, 0],
        phi=kin[:, 1],
        tip_x=kin[:, 2],
        tip_z=kin[:, 3],
    )


def collect_episode(
    env,
    act_fn,
    *,
    seed: int | None = None,
    render: bool = False,
    max_steps: int | None = None,
) -> Episode:
    obs, _ = env.reset(seed=seed)
    observations = [np.asarray(obs, dtype=np.float64)]
    actions = []
    rewards = []
    cart_x, phi, tip_x, tip_z = [], [], [], []
    frames = []

    x, ph, tx, tz = kinematics_from_obs(obs)
    cart_x.append(x)
    phi.append(ph)
    tip_x.append(tx)
    tip_z.append(tz)
    if render:
        frame = env.render()
        if frame is not None:
            frames.append(np.asarray(frame))

    steps = 0
    terminated = truncated = False
    while not (terminated or truncated):
        if max_steps is not None and steps >= max_steps:
            break
        action = act_fn(obs)
        obs, reward, terminated, truncated, _ = env.step(action)
        observations.append(np.asarray(obs, dtype=np.float64))
        actions.append(action)
        rewards.append(float(reward))
        x, ph, tx, tz = kinematics_from_obs(obs)
        cart_x.append(x)
        phi.append(ph)
        tip_x.append(tx)
        tip_z.append(tz)
        if render:
            frame = env.render()
            if frame is not None:
                frames.append(np.asarray(frame))
        steps += 1

    return Episode(
        observations=np.stack(observations),
        actions=np.array(actions, dtype=object),
        rewards=np.asarray(rewards, dtype=np.float64),
        cart_x=np.asarray(cart_x),
        phi=np.asarray(phi),
        tip_x=np.asarray(tip_x),
        tip_z=np.asarray(tip_z),
        frames=frames,
    )


def evaluate(env, act_fn, n_episodes: int, seed: int = 0) -> tuple[float, float]:
    returns = []
    for i in range(n_episodes):
        ep = collect_episode(env, act_fn, seed=seed + i, render=False)
        returns.append(ep.return_)
    arr = np.asarray(returns)
    return float(arr.mean()), float(arr.std())


class CsvLogger:
    def __init__(self, path: str | Path, fieldnames: list[str]):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fieldnames = fieldnames
        self._file = self.path.open("w", newline="")
        self._writer = csv.DictWriter(self._file, fieldnames=fieldnames)
        self._writer.writeheader()
        self._file.flush()

    def log(self, **row):
        self._writer.writerow(row)
        self._file.flush()

    def close(self):
        self._file.close()
