"""Helpers for PA4_student.ipynb: launch training runs and display the figures they write."""

from __future__ import annotations

import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path("artifacts")
LOGS = Path("logs") / "notebook"


def show(*paths, width: int | None = None):
    """Display saved images and GIFs inline."""
    from IPython.display import Image, display

    for p in paths:
        p = Path(p)
        if p.exists():
            display(Image(filename=str(p), width=width))
        else:
            print(f"(missing: {p})")


def _run_dir(algo: str, discrete: bool, seed: int, out) -> tuple[Path, Path]:
    out = Path(out) if out is not None else ROOT / "seeds" / f"seed{seed}"
    return out, out / f"{algo}_{'discrete' if discrete else 'continuous'}"


def train(algo: str, discrete: bool, seed: int = 0, steps: int = 100_000, out=None,
          kl_lambda: float | None = None, force: bool = False, quiet: bool = False) -> Path:
    """Run `python -m pa4.train` and return the run directory.

    Skips the run if its results already exist, unless force=True. The full output goes to
    logs/notebook/; unless quiet, every 10th iteration and the final summary are printed."""
    out, run_dir = _run_dir(algo, discrete, seed, out)
    if not force and (run_dir / "episodes" / "after.npz").exists():
        if not quiet:
            print(f"{run_dir}: already trained, skipping (pass force=True to retrain)")
        return run_dir
    cmd = [sys.executable, "-m", "pa4.train", "--algo", algo, "--seed", str(seed),
           "--steps", str(steps), "--out", str(out)]
    if discrete:
        cmd.append("--discrete")
    if kl_lambda is not None:
        cmd += ["--kl-lambda", str(kl_lambda)]
    LOGS.mkdir(parents=True, exist_ok=True)
    log_path = LOGS / f"{'_'.join(out.parts)}_{run_dir.name}.log"
    if not quiet:
        print(f"training {run_dir} (log: {log_path})")
    with open(log_path, "w") as log:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in proc.stdout:
            log.write(line)
            m = re.search(r"iter=\s*(\d+)", line)
            if not quiet and (m is None or int(m.group(1)) % 10 == 0):
                print(line, end="")
        proc.wait()
    if proc.returncode != 0:
        tail = "".join(log_path.read_text().splitlines(keepends=True)[-20:])
        raise RuntimeError(f"training failed for {run_dir}; end of {log_path}:\n{tail}")
    return run_dir


def train_many(runs: list[dict], workers: int = 4) -> list[Path]:
    """Train several runs in parallel; each dict holds keyword arguments for `train`."""

    def one(kw):
        run_dir = train(**kw, quiet=True)
        with open(run_dir / "train.csv") as f:
            final = f.read().strip().splitlines()[-1].split(",")
        sys.stdout.write(f"done: {run_dir}  (final eval return {float(final[2]):.0f} at {int(final[0]):,} steps)\n")
        return run_dir

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(one, runs))
