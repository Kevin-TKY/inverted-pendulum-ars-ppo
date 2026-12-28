"""Audit the six controller settings in a results CSV using only standard Python."""

import argparse
import csv
import math
from pathlib import Path
from statistics import fmean, median

ARCHIVE = Path(__file__).resolve().parent / "docs/results.csv"
LABELS = {
    ("ars_continuous", ""): "Continuous ARS",
    ("ars_discrete", ""): "Discrete ARS",
    ("ppo_continuous", "1"): "Continuous PPO · λ = 1",
    ("ppo_continuous", "0"): "Continuous PPO · λ = 0",
    ("ppo_discrete", "1"): "Discrete PPO · λ = 1",
    ("ppo_discrete", "0"): "Discrete PPO · λ = 0",
}


FIELDS = {
    "controller",
    "seed",
    "kl_lambda",
    "steps",
    "seconds",
    "first_hit",
    "final_return",
    "rollout_steps",
    "mean_abs_phi_rad",
    "max_abs_x_m",
    "mean_kl",
    "peak_kl",
}
OPTIONAL = {"first_hit", "mean_kl", "peak_kl", "kl_lambda"}


def read_runs(path=ARCHIVE):
    """Index by controller, penalty and seed, requiring the same seeds in every group."""
    groups = {key: {} for key in LABELS}
    with Path(path).open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if set(reader.fieldnames or []) != FIELDS or len(reader.fieldnames) != len(FIELDS):
            raise ValueError("Unexpected results.csv columns")
        for line, row in enumerate(reader, 2):
            if None in row or None in row.values() or any(not row[k] for k in FIELDS - OPTIONAL):
                raise ValueError(f"Incomplete metrics at line {line}")
            key = row["controller"], row["kl_lambda"]
            seed = int(row["seed"])
            if key not in groups or seed in groups[key] or seed < 0:
                raise ValueError(f"Unexpected or duplicate configuration at line {line}")
            run = {
                k: float(v) if v else None
                for k, v in row.items()
                if k not in ("controller", "kl_lambda", "seed")
            }
            hit = run["first_hit"]
            if (
                any(v is not None and not math.isfinite(v) for v in run.values())
                or not 0 <= run["final_return"] <= 1000
                or any(not run[k].is_integer() for k in ("steps", "rollout_steps"))
                or run["steps"] < 1
                or not 1 <= run["rollout_steps"] <= 1000
                or (hit is not None and (not hit.is_integer() or not 0 <= hit <= run["steps"]))
                or (hit is None and run["final_return"] == 1000)
                or any(run[k] < 0 for k in ("seconds", "mean_abs_phi_rad", "max_abs_x_m"))
                or any((run[k] is None) != (key[1] == "") for k in ("mean_kl", "peak_kl"))
            ):
                raise ValueError(f"Inconsistent metrics at line {line}")
            groups[key][seed] = run
    seeds = next(iter(groups.values())).keys()
    if not seeds or any(group.keys() != seeds for group in groups.values()):
        raise ValueError("Expected six configurations with matching seed sets")
    return groups


def summarize(group):
    """Count failures in the time-to-hit ranking, and condition motion on full duration."""
    rows = list(group.values())
    hits = sorted(r["first_hit"] for r in rows if r["first_hit"] is not None)
    full = [r for r in rows if r["rollout_steps"] == 1000]
    needed = (len(rows) + 1) // 2
    return {
        "ever": len(hits),
        "ended": sum(r["final_return"] == 1000 for r in rows),
        "half_hit": hits[needed - 1] if len(hits) >= needed else None,
        "final": fmean(r["final_return"] for r in rows),
        "seconds": median(r["seconds"] for r in rows),
        "full": len(full),
        "tilt": fmean(r["mean_abs_phi_rad"] for r in full) if full else None,
        "travel": fmean(r["max_abs_x_m"] for r in full) if full else None,
        "kl": fmean(r["mean_kl"] for r in rows) if rows[0]["mean_kl"] is not None else None,
    }


def report(groups):
    print("Controller               Hit  End   Half-hit   Final   Full   Tilt(rad)   Peak x(m)")

    def number(v, digits):
        return "—" if v is None else f"{v:.{digits}f}"

    for key, label in LABELS.items():
        group = groups[key]
        s = summarize(group)
        print(
            f"{label:23} {s['ever']:3} {s['ended']:4} {number(s['half_hit'], 0):>10}"
            f" {s['final']:7.1f} {s['full']:6} {number(s['tilt'], 5):>11} {number(s['travel'], 3):>11}"
        )
    print(
        f"Counts out of {len(group)} seeds. Half-hit is the first step by which at least half reached 1,000."
    )
    print("Tilt and peak displacement use only full-length rollouts at reset seed 12345.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, nargs="?", default=ARCHIVE)
    args = parser.parse_args()
    report(read_runs(args.csv))
