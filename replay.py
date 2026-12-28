"""Replay a trained controller in MuJoCo without rendering or retraining."""

import argparse
import json
from contextlib import closing
from pathlib import Path

import numpy as np
import torch

from pendulum_rl.env import make_env
from pendulum_rl.experiment import VIS_SEED, load_controller
from pendulum_rl.rollout import Episode, collect_episode


def replay(folder, seed=VIS_SEED):
    info = json.loads((folder / "policy.json").read_text())
    actions = info["n_actions"]
    with closing(make_env(discrete=info["discrete"], n_actions=actions)) as env:
        episode = collect_episode(env, load_controller(folder, env), seed=seed)
    if seed == VIS_SEED:
        saved = Episode.load(folder / "episodes/after.npz")
        np.testing.assert_allclose(episode.observations, saved.observations, rtol=1e-6, atol=1e-8)
        np.testing.assert_array_equal(episode.rewards, saved.rewards)
    return episode


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--seed", type=int, default=VIS_SEED)
    args = parser.parse_args()
    torch.set_num_threads(1)
    ep = replay(args.folder, args.seed)
    print(f"seed={args.seed}  steps={ep.length}  return={ep.return_:.0f}")
    if args.seed == VIS_SEED:
        print("Verified saved observations and rewards.")
