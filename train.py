"""Train ARS or PPO on the inverted pendulum and dump logs, checkpoints and figures."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from pa4.ars import ARSConfig, policy_from_env, train_ars
from pa4.env import make_env
from pa4.ppo import PPOConfig, make_policy, train_ppo
from pa4.rollout import collect_episode
from pa4.vis import (
    animate_episodes,
    plot_before_after,
    plot_checkpoint_progress,
    plot_learning_curve,
    plot_path_in_space,
    plot_trajectory,
    plot_training_diagnostics,
    save_gif,
)

CHECKPOINT_FRACS = (0.0, 0.1, 0.25, 0.5, 1.0)
VIS_SEED = 12345  # same initial state for every visualized rollout


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--algo", choices=["ars", "ppo"], default="ars")
    p.add_argument("--discrete", action="store_true")
    p.add_argument("--n-actions", type=int, default=6)
    p.add_argument("--steps", type=int, default=100_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--kl-lambda", type=float, default=PPOConfig.kl_lambda, help="PPO KL penalty weight lambda")
    p.add_argument("--out", type=str, default=None,
                   help="output root (default: artifacts/seeds/seed<N>, or artifacts/lambda<L>/seed<N> for PPO with a non-default --kl-lambda)")
    return p.parse_args()


class CheckpointRecorder:
    """Records one rollout the first time training passes each fraction of the budget."""

    def __init__(self, env, total_timesteps: int, out_dir: Path):
        self.env = env
        self.targets = [int(f * total_timesteps) for f in CHECKPOINT_FRACS]
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.episodes = {}

    def __call__(self, timesteps: int, act_fn):
        while self.targets and timesteps >= self.targets[0]:
            self.targets.pop(0)
            ep = collect_episode(self.env, act_fn, seed=VIS_SEED)
            label = f"{timesteps / 1000:.0f}k steps"
            self.episodes[label] = ep
            ep.save(self.out_dir / f"ckpt_{timesteps:07d}.npz")


def main():
    args = parse_args()
    tag = "discrete" if args.discrete else "continuous"
    if args.out is None:
        # one folder per seed, so runs with different seeds (or KL weights) never overwrite each other
        group = "seeds" if args.algo == "ars" or args.kl_lambda == PPOConfig.kl_lambda else f"lambda{args.kl_lambda:g}"
        args.out = f"artifacts/{group}/seed{args.seed}"
    run_dir = Path(args.out) / f"{args.algo}_{tag}"
    run_dir.mkdir(parents=True, exist_ok=True)
    name = f"{args.algo.upper()} ({tag}{f', K={args.n_actions}' if args.discrete else ''})"

    env_kwargs = dict(discrete=args.discrete, n_actions=args.n_actions)
    env = make_env(**env_kwargs, seed=args.seed)
    vis_env = make_env(**env_kwargs, render_mode="rgb_array")
    recorder = CheckpointRecorder(make_env(**env_kwargs), args.steps, run_dir / "episodes")

    if args.algo == "ars":
        policy = policy_from_env(env, discrete=args.discrete)
        act_fn = policy.act
        before = collect_episode(vis_env, act_fn, seed=VIS_SEED, render=True)
        t0 = time.perf_counter()
        train_ars(env, policy, args.steps, ARSConfig(seed=args.seed), run_dir / "train.csv",
                  on_iteration=recorder)
        np.save(run_dir / "W.npy", policy.get_weights())
    else:
        import torch

        cfg = PPOConfig(seed=args.seed, kl_lambda=args.kl_lambda)
        pb = make_policy(env, cfg)
        act_fn = lambda o: pb.act(o, deterministic=True)  # noqa: E731
        before = collect_episode(vis_env, act_fn, seed=VIS_SEED, render=True)
        t0 = time.perf_counter()
        train_ppo(env, args.steps, cfg, run_dir / "train.csv", pb=pb, on_iteration=recorder)
        torch.save(pb.state_dict(), run_dir / "ppo.pt")
    (run_dir / "train_time.txt").write_text(f"{time.perf_counter() - t0:.1f}\n")  # wall-clock seconds

    after = collect_episode(vis_env, act_fn, seed=VIS_SEED, render=True)
    before.save(run_dir / "episodes" / "before.npz")
    after.save(run_dir / "episodes" / "after.npz")

    plot_trajectory(after, run_dir / "trajectory_trained.png", title=f"{name}: trained policy")
    plot_before_after(before, after, run_dir / "before_after.png",
                      titles=(f"{name}: before training", f"{name}: after training"))
    plot_path_in_space({"Before training": before, "After training": after}, run_dir / "path_in_space.png")
    plot_checkpoint_progress(recorder.episodes, run_dir / "checkpoints.png",
                             title=f"{name}: pole angle at training checkpoints")
    plot_learning_curve(run_dir / "train.csv", run_dir / "learning_curve.png", label=name)
    if args.algo == "ppo":
        plot_training_diagnostics(run_dir / "train.csv", run_dir / "diagnostics.png",
                                  title=f"{name}: training diagnostics")
    animate_episodes({"Before training": before, "After training": after},
                     run_dir / "before_after.gif")
    save_gif(after.frames, run_dir / "mujoco_trained.gif", fps=25)
    save_gif(before.frames, run_dir / "mujoco_before.gif", fps=25)
    print(f"before return={before.return_:.0f}  after return={after.return_:.0f}  -> {run_dir}")
    env.close()
    vis_env.close()


if __name__ == "__main__":
    main()
