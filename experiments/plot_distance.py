"""Plot how far the agents get while they train, to check that they learn.

Reads the Monitor log of every run (results/custom/<run>/<algo>/seed_<n>/
train.monitor.csv) and draws the rolling mean of the distance reached per
episode against training steps: one thin line per seed, plus the mean over
seeds. A run that learns climbs above the level of a random policy; compare
with the "random" and "idle" rows of experiments.eval_custom --baselines.

    uv run python -m experiments.plot_distance
    uv run python -m experiments.plot_distance --run randomised-hidden_cramp --window 200

Outputs plots/distance_<run>.png (one panel per algorithm) next to the logs and
prints, for every run, the first and last rolling distance so you can read it
without opening the picture.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

GRID = 200  # points of the common step axis used to average seeds


def load_curve(path, window):
    """Returns (steps, rolling mean distance) of one Monitor log, or None if too short."""
    data = pd.read_csv(path, skiprows=1)  # first line is a '#' header with the settings
    if "distance" not in data or len(data) < 2:
        return None
    steps = data["l"].cumsum().to_numpy()
    rolling = data["distance"].rolling(window, min_periods=max(1, window // 5)).mean()
    return steps, rolling.to_numpy()


def mean_over_seeds(curves):
    """Interpolates every seed on a shared step axis (up to the shortest run)."""
    stop = min(steps[-1] for steps, _ in curves)
    axis = np.linspace(min(steps[0] for steps, _ in curves), stop, GRID)
    values = np.vstack([np.interp(axis, steps, y) for steps, y in curves])
    return axis, values.mean(axis=0)


def plot_run(run_dir, window, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    algos = sorted(p for p in run_dir.iterdir() if p.is_dir() and p.name != "eval")
    curves = {}
    for algo in algos:
        found = [load_curve(log, window) for log in sorted(algo.glob("seed_*/train.monitor.csv"))]
        found = [c for c in found if c is not None]
        if found:
            curves[algo.name] = found
    if not curves:
        return None

    fig, axes = plt.subplots(1, len(curves), figsize=(5.5 * len(curves), 4.5),
                             squeeze=False, sharey=True)
    for ax, (algo, found) in zip(axes[0], curves.items()):
        for steps, y in found:
            ax.plot(steps, y, alpha=0.35, linewidth=1)
        axis, mean = mean_over_seeds(found)
        ax.plot(axis, mean, color="black", linewidth=2, label=f"mean of {len(found)} seeds")
        ax.set_title(algo)
        ax.set_xlabel("Training steps")
        ax.grid(True)
        ax.legend(fontsize=8)
        first, last = np.nanmean([y[min(len(y) - 1, window - 1)] for _, y in found]), \
            np.nanmean([y[-1] for _, y in found])
        print(f"{run_dir.name}/{algo:<14} seeds {len(found)} | rolling distance: "
              f"early {first:5.2f} m -> now {last:5.2f} m")
    axes[0][0].set_ylabel(f"Distance per episode (m), {window}-episode rolling mean")
    fig.suptitle(f"Learning curves: {run_dir.name}")
    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"distance_{run_dir.name}.png"
    fig.savefig(target)
    plt.close(fig)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", default="results/custom")
    parser.add_argument("--run", nargs="*", help="run folders to plot (default: all)")
    parser.add_argument("--window", type=int, default=100, help="episodes in the rolling mean")
    parser.add_argument("--out", help="where to save (default: <results-dir>/plots)")
    args = parser.parse_args()

    root = Path(args.results_dir)
    runs = [root / r for r in args.run] if args.run else \
        sorted(p for p in root.iterdir() if p.is_dir() and p.name not in ("eval", "plots")) \
        if root.exists() else []
    if not runs:
        raise SystemExit(f"No runs found in {root}")
    made = [plot_run(r, args.window, Path(args.out) if args.out else root / "plots") for r in runs]
    made = [m for m in made if m]
    if not made:
        raise SystemExit("No train.monitor.csv logs with a distance column found.")
    print("saved:", *made, sep="\n  ")


if __name__ == "__main__":
    main()
