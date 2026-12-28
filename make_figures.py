"""Build comparison figures from single runs or a benchmark output directory."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from pendulum_rl.rollout import Episode
from pendulum_rl.vis import (
    SERIES,
    animate_episodes,
    plot_learning_curves,
    plot_learning_curves_seeds,
    plot_path_in_space,
    plot_seed_metrics,
)

RUNS = {
    "ARS · continuous": "ars_continuous",
    "ARS · discrete": "ars_discrete",
    "PPO · continuous": "ppo_continuous",
    "PPO · discrete": "ppo_discrete",
}

METRICS = {
    "steps_to_max": "env steps to first eval return = 1000 (k)",
    "final_return": "final eval return",
    "mean_abs_phi": "trained rollout: mean |φ| (rad)",
    "max_abs_x": "trained rollout: max |cart x| (m)",
}


def run_metrics(run_dir: Path) -> dict[str, float]:
    with open(run_dir / "train.csv") as f:
        rows = list(csv.DictReader(f))
    ret = np.array([float(r["mean_return"]) for r in rows])
    steps = np.array([int(r["timesteps"]) for r in rows])
    hit = np.flatnonzero(ret >= 1000)
    obs = Episode.load(run_dir / "episodes" / "after.npz").observations
    return {
        "steps_to_max": steps[hit[0]] / 1000.0 if len(hit) else np.nan,
        "final_return": ret[-1],
        "mean_abs_phi": float(np.abs(obs[:, 1]).mean()),
        "max_abs_x": float(np.abs(obs[:, 0]).max()),
    }


def final_return(run_dir: Path) -> float:
    with open(run_dir / "train.csv") as f:
        return float(list(csv.DictReader(f))[-1]["mean_return"])


def comparison_runs(out: Path) -> dict[str, Path]:
    """One run per configuration for the side-by-side figures: the lowest seed whose final eval
    return is 1000, falling back to artifacts/<run>/ when no seed run solved the task."""
    seed_dirs = sorted(
        (d for d in (out / "seeds").glob("seed*") if d.name[4:].isdigit()),
        key=lambda d: int(d.name[4:]),
    )
    runs = {}
    for label, run in RUNS.items():
        solved = [
            d / run
            for d in seed_dirs
            if (d / run / "episodes" / "after.npz").exists() and final_return(d / run) >= 1000
        ]
        if solved:
            runs[label] = solved[0]
        elif (out / run / "train.csv").exists():
            runs[label] = out / run
    return runs


def lambda_ablation(out: Path):
    """PPO with the default KL penalty (lambda = 1, artifacts/seeds/) against lambda = 0 (artifacts/lambda0/)."""
    runs, colors = {}, []
    for k, (name, run) in enumerate(
        [("continuous", "ppo_continuous"), ("discrete", "ppo_discrete")]
    ):
        for lam, root in [("1", out / "seeds"), ("0", out / "lambda0")]:
            csvs = sorted(root.glob(f"seed*/{run}/train.csv"))
            if csvs:
                runs[f"PPO · {name}, λ = {lam}"] = csvs
                colors.append(SERIES[2 + k])
    if len(runs) == 4:
        plot_learning_curves_seeds(runs, out / "lambda0_curves.png", colors=colors)


def seed_summary(out: Path):
    seed_dirs = sorted(
        (d for d in (out / "seeds").glob("seed*") if d.name[4:].isdigit()),
        key=lambda d: int(d.name[4:]),
    )
    table = {}
    for label, run in RUNS.items():
        dirs = [d / run for d in seed_dirs if (d / run / "episodes" / "after.npz").exists()]
        if dirs:
            table[label] = {"dirs": dirs, **{k: [] for k in METRICS}}
            for d in dirs:
                for k, v in run_metrics(d).items():
                    table[label][k].append(v)
    if not table:
        return
    plot_learning_curves_seeds(
        {k: [d / "train.csv" for d in v["dirs"]] for k, v in table.items()},
        out / "learning_curves_seeds.png",
    )
    plot_seed_metrics(table, out / "seed_metrics.png", METRICS)

    lines = ["| config | seeds | " + " | ".join(METRICS) + " |", "|---" * (len(METRICS) + 2) + "|"]
    for label, v in table.items():
        cells = []
        for k in METRICS:
            a = np.asarray(v[k], dtype=float)
            n_ok = int(np.isfinite(a).sum())
            s = f"{np.nanmean(a):.3g} ± {np.nanstd(a):.2g}" if n_ok else "—"
            if n_ok < len(a):
                s += f" ({len(a) - n_ok} never)"
            cells.append(s)
        lines.append(f"| {label} | {len(v['dirs'])} | " + " | ".join(cells) + " |")
    (out / "seed_summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=str, default="artifacts")
    out = Path(p.parse_args().out)
    runs = comparison_runs(out)
    if runs:
        plot_learning_curves(
            {k: d / "train.csv" for k, d in runs.items()}, out / "learning_curves.png"
        )
        trained = {k: Episode.load(d / "episodes" / "after.npz") for k, d in runs.items()}
        plot_path_in_space(trained, out / "trained_paths.png")
        animate_episodes(trained, out / "trained_comparison.gif")
        print(f"wrote single-seed comparison figures for {list(runs)} to {out}")
    seed_summary(out)
    lambda_ablation(out)


if __name__ == "__main__":
    main()
