"""Train ARS or PPO on the inverted pendulum and dump logs, checkpoints and figures."""

from __future__ import annotations

import argparse
import json
import time
from contextlib import ExitStack
from pathlib import Path

import torch

from pendulum_rl.ars import ARSConfig, policy_from_env, train_ars
from pendulum_rl.env import make_env
from pendulum_rl.experiment import VIS_SEED, metadata, save_policy
from pendulum_rl.ppo import PPOConfig, make_policy, train_ppo
from pendulum_rl.rollout import collect_episode
from pendulum_rl.vis import (
    animate_episodes,
    plot_before_after,
    plot_checkpoint_progress,
    plot_learning_curve,
    plot_path_in_space,
    plot_training_diagnostics,
    plot_trajectory,
    save_gif,
)

CHECKPOINT_FRACS = (0.0, 0.1, 0.25, 0.5, 1.0)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--algo", choices=["ars", "ppo"], default="ars")
    p.add_argument("--discrete", action="store_true")
    p.add_argument("--n-actions", type=int, default=6)
    p.add_argument("--steps", type=int, default=100_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--kl-lambda", type=float, default=PPOConfig.kl_lambda, help="PPO KL penalty weight lambda"
    )
    p.add_argument(
        "--out",
        type=str,
        default=None,
        help="output root (default: artifacts/seeds/seed<N>, or artifacts/lambda<L>/seed<N> for PPO with a non-default --kl-lambda)",
    )
    p.add_argument(
        "--video", action="store_true", help="Also render MuJoCo RGB videos (requires OpenGL)"
    )
    args = p.parse_args()
    if args.steps < 1 or args.n_actions < 2 or not 0 <= args.seed < 2**32:
        p.error("Use positive steps, at least two action bins and an unsigned 32-bit seed.")
    if not 0 <= args.kl_lambda < float("inf"):
        p.error("Use a finite, nonnegative KL weight.")
    return args


class CheckpointRecorder:
    """Records one rollout the first time training passes each fraction of the budget."""

    def __init__(self, env, total_timesteps: int, out_dir: Path):
        self.env = env
        self.targets = [int(f * total_timesteps) for f in CHECKPOINT_FRACS]
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.episodes = {}

    def __call__(self, timesteps: int, act_fn):
        if self.targets and timesteps >= self.targets[0]:
            while self.targets and timesteps >= self.targets[0]:
                self.targets.pop(0)
            ep = collect_episode(self.env, act_fn, seed=VIS_SEED)
            label = f"{timesteps:,} steps"
            self.episodes[label] = ep
            ep.save(self.out_dir / f"ckpt_{timesteps:07d}.npz")


def main():
    torch.set_num_threads(1)
    with ExitStack() as resources:
        train(parse_args(), resources)


def train(args, resources):
    tag = "discrete" if args.discrete else "continuous"
    if args.out is None:
        # one folder per seed, so runs with different seeds (or KL weights) never overwrite each other
        group = (
            "seeds"
            if args.algo == "ars" or args.kl_lambda == PPOConfig.kl_lambda
            else f"lambda{args.kl_lambda:g}"
        )
        args.out = f"artifacts/{group}/seed{args.seed}"
    run_dir = Path(args.out) / f"{args.algo}_{tag}"
    if run_dir.exists():
        raise SystemExit(f"{run_dir} already exists. Choose a fresh --out directory.")
    run_dir.mkdir(parents=True)
    config = metadata(args.steps, [args.seed], 1, args.n_actions)
    (run_dir / "run.json").write_text(json.dumps(config, indent=2) + "\n")
    name = f"{args.algo.upper()} ({tag}{f', K={args.n_actions}' if args.discrete else ''})"

    env_kwargs = {"discrete": args.discrete, "n_actions": args.n_actions}
    env = make_env(**env_kwargs, seed=args.seed)
    resources.callback(env.close)
    vis_env = make_env(**env_kwargs, render_mode="rgb_array" if args.video else None)
    resources.callback(vis_env.close)
    recorder = CheckpointRecorder(make_env(**env_kwargs), args.steps, run_dir / "episodes")

    resources.callback(recorder.env.close)
    if args.algo == "ars":
        cfg = ARSConfig(seed=args.seed)
        policy = policy_from_env(env, discrete=args.discrete)
        act_fn = policy.act
        before = collect_episode(vis_env, act_fn, seed=VIS_SEED, render=args.video)
        t0 = time.perf_counter()
        train_ars(env, policy, args.steps, cfg, run_dir / "train.csv", on_iteration=recorder)
    else:
        cfg = PPOConfig(seed=args.seed, kl_lambda=args.kl_lambda)
        policy = make_policy(env, cfg)

        def act_fn(obs):
            return policy.act(obs, deterministic=True)

        before = collect_episode(vis_env, act_fn, seed=VIS_SEED, render=args.video)
        t0 = time.perf_counter()
        train_ppo(env, args.steps, cfg, run_dir / "train.csv", pb=policy, on_iteration=recorder)
    (run_dir / "train_time.txt").write_text(
        f"{time.perf_counter() - t0:.1f}\n"
    )  # wall-clock seconds

    save_policy(run_dir, policy, cfg, args.discrete)
    after = collect_episode(vis_env, act_fn, seed=VIS_SEED, render=args.video)
    before.save(run_dir / "episodes" / "before.npz")
    after.save(run_dir / "episodes" / "after.npz")

    plot_trajectory(after, run_dir / "trajectory_trained.png", title=f"{name}: trained policy")
    plot_before_after(
        before,
        after,
        run_dir / "before_after.png",
        titles=(f"{name}: before training", f"{name}: after training"),
    )
    plot_path_in_space(
        {"Before training": before, "After training": after}, run_dir / "path_in_space.png"
    )
    plot_checkpoint_progress(
        recorder.episodes,
        run_dir / "checkpoints.png",
        title=f"{name}: pole angle at training checkpoints",
    )
    plot_learning_curve(run_dir / "train.csv", run_dir / "learning_curve.png", label=name)
    if args.algo == "ppo":
        plot_training_diagnostics(
            run_dir / "train.csv",
            run_dir / "diagnostics.png",
            title=f"{name}: training diagnostics",
        )
    animate_episodes(
        {"Before training": before, "After training": after}, run_dir / "before_after.gif"
    )
    if args.video:
        save_gif(after.frames, run_dir / "mujoco_trained.gif", fps=25)
        save_gif(before.frames, run_dir / "mujoco_before.gif", fps=25)
    print(f"before return={before.return_:.0f}  after return={after.return_:.0f}  -> {run_dir}")


if __name__ == "__main__":
    main()
