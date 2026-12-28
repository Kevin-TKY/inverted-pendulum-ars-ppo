"""Reproduce the README benchmark without an OpenGL context or per-run videos."""

import argparse
import csv
import json
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import torch

from make_figures import RUNS, comparison_runs, run_metrics
from pendulum_rl.ars import ARSConfig, policy_from_env, train_ars
from pendulum_rl.env import make_env
from pendulum_rl.experiment import VIS_SEED, metadata, save_policy
from pendulum_rl.ppo import PPOConfig, make_policy, train_ppo
from pendulum_rl.rollout import Episode, collect_episode
from pendulum_rl.vis import plot_before_after, plot_training_diagnostics


def run_trial(job):
    root, name, seed, penalty, steps = job
    algo, space = name.split("_")
    discrete = space == "discrete"
    group = "lambda0" if penalty == 0 else "seeds"
    out = root / group / f"seed{seed}" / name
    (out / "episodes").mkdir(parents=True, exist_ok=True)
    log = out / "train.csv"

    torch.set_num_threads(1)
    env = make_env(discrete=discrete, seed=seed)
    try:
        if algo == "ars":
            cfg = ARSConfig(seed=seed)
            policy = policy_from_env(env, discrete)
            act = policy.act
        else:
            cfg = PPOConfig(seed=seed, kl_lambda=penalty)
            policy = make_policy(env, cfg)

            def act(obs):
                return policy.act(obs, deterministic=True)

        before = collect_episode(env, act, seed=VIS_SEED)
        with (out / "training.log").open("w") as stream, redirect_stdout(stream):
            start = time.perf_counter()
            if algo == "ars":
                train_ars(env, policy, steps, cfg, log)
            else:
                train_ppo(env, steps, cfg, log, pb=policy)
            seconds = time.perf_counter() - start
        after = collect_episode(env, act, seed=VIS_SEED)
    finally:
        env.close()

    save_policy(out, policy, cfg, discrete)
    before.save(out / "episodes/before.npz")
    after.save(out / "episodes/after.npz")
    (out / "train_time.txt").write_text(f"{seconds:.3f}\n")
    with log.open() as stream:
        rows = list(csv.DictReader(stream))
    metrics = run_metrics(out)
    kl = [float(row["approx_kl"]) for row in rows[1:]] if algo == "ppo" else []
    return {
        "controller": name,
        "seed": seed,
        "kl_lambda": penalty,
        "steps": rows[-1]["timesteps"],
        "seconds": round(seconds, 3),
        "first_hit": next((r["timesteps"] for r in rows if float(r["mean_return"]) >= 1000), None),
        "final_return": metrics["final_return"],
        "rollout_steps": after.length,
        "mean_abs_phi_rad": metrics["mean_abs_phi"],
        "max_abs_x_m": metrics["max_abs_x"],
        "mean_kl": np.mean(kl) if kl else None,
        "peak_kl": max(kl, default=None),
    }


def plot_comparisons(root, seeds):
    """Compare PPO at matched updates and inspect the rollouts used in the demo."""
    import matplotlib.pyplot as plt

    for label, run in comparison_runs(root).items():
        before = Episode.load(run / "episodes/before.npz")
        after = Episode.load(run / "episodes/after.npz")
        plot_before_after(
            before,
            after,
            run / "before_after.png",
            titles=(f"{label} · before training", f"{label} · after training"),
        )
        if run.name.startswith("ppo"):
            for group, penalty in [("seeds", 1), ("lambda0", 0)]:
                path = root / group / run.parent.name / run.name
                plot_training_diagnostics(
                    path / "train.csv",
                    path / "diagnostics.png",
                    title=f"{label} · {run.parent.name} · λ = {penalty}",
                )

    fig, axes = plt.subplots(2, 2, figsize=(10, 5.6), sharex=True, sharey="row")
    for col, space in enumerate(("continuous", "discrete")):
        axes[0, col].set_title(f"PPO · {space}")
        for group, label, color in [("seeds", "λ = 1", "#175db2"), ("lambda0", "λ = 0", "#cc501d")]:
            logs = [
                np.genfromtxt(
                    root / group / f"seed{s}" / f"ppo_{space}" / "train.csv",
                    delimiter=",",
                    names=True,
                )
                for s in seeds
            ]
            for row, field in enumerate(("mean_return", "approx_kl")):
                # The initial evaluation precedes any KL measurement.
                start = 1 if field == "approx_kl" else 0
                x = logs[0]["timesteps"][start:] / 1000
                values = np.stack([log[field][start:] for log in logs])
                lo, mid, hi = np.percentile(values, [25, 50, 75], axis=0)
                ax = axes[row, col]
                ax.fill_between(x, lo, hi, color=color, alpha=0.15, linewidth=0)
                ax.plot(x, mid, color=color, label=label)
        axes[1, col].set_xlabel("Environment steps (thousands)")
    axes[0, 0].set_ylabel("Evaluation return")
    axes[1, 0].set_ylabel("Approximate KL (log scale)")
    axes[1, 0].set_yscale("log")
    fig.suptitle(
        "PPO penalty ablation · median and middle 50% of seeds",
        x=0.02,
        ha="left",
        fontsize=11,
        fontweight="bold",
    )
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper right", ncol=2)
    fig.tight_layout()
    fig.savefig(root / "kl-ablation.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("artifacts/benchmark"))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(5)))
    parser.add_argument("--steps", type=int, default=100_000)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.steps < 1 or args.workers < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use positive steps and workers, and unique seeds.")
    if not all(0 <= s < 2**32 for s in args.seeds):
        parser.error("Seeds must be unsigned 32-bit integers.")
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        parser.error("Choose a new or empty --out directory to avoid mixing runs.")
    torch.set_num_threads(1)
    jobs = [
        (args.out, name, seed, penalty, args.steps)
        for name in RUNS.values()
        for penalty in ([1, 0] if name.startswith("ppo") else [None])
        for seed in args.seeds
    ]
    args.out.mkdir(parents=True, exist_ok=True)
    config = metadata(args.steps, args.seeds, args.workers)
    config["ppo_kl_weights"] = [1, 0]
    (args.out / "run.json").write_text(json.dumps(config, indent=2) + "\n")
    with (
        ProcessPoolExecutor(args.workers) as pool,
        (args.out / "results.csv").open("w", newline="") as f,
    ):
        for i, row in enumerate(pool.map(run_trial, jobs), 1):
            if i == 1:
                writer = csv.DictWriter(f, fieldnames=row.keys(), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            print(
                f"{i}/{len(jobs)} {row['controller']} seed={row['seed']} "
                f"lambda={row['kl_lambda']} final={row['final_return']} ({row['seconds']}s)",
                flush=True,
            )
    plot_comparisons(args.out, args.seeds)


if __name__ == "__main__":
    main()
