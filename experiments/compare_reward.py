from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Compares the baseline (original reward) with the shaped-reward runs, seed by seed.
# Hypothesis: shaping makes the agent reach 20 m / 50 m in fewer training steps (same seeds, same budget).
# Judge by steps-to-distance, final distance and success rate - NOT by raw reward (not comparable).

ALGO = "dqn" # change accordingly
BASELINE_DIR = Path("results") / ALGO
REWARD_DIR = Path("results/reward") / ALGO
OUT_DIR = Path("results/reward")
BASE_SEED = 10          # run r <-> seed BASE_SEED + (r - 1) * 1000
BIN = 20_000            # training-step bin for the learning curves
TARGETS = [20, 50]      # metres
FINAL_WINDOW = 100_000  # final performance = mean over the last FINAL_WINDOW training steps


def load_monitor(base):
    frames = []
    for path in sorted(base.glob("seed_*/train.monitor.csv")):
        m = pd.read_csv(path, skiprows=1)
        m["seed"] = int(path.parent.name.split("_")[1])
        m["steps"] = m["l"].cumsum()
        frames.append(m)
    if not frames:
        raise FileNotFoundError(f"No train.monitor.csv files under {base}")
    return pd.concat(frames, ignore_index=True)


def binned(m):
    m = m.assign(bin=(m["steps"] // BIN) * BIN + BIN)
    return m.groupby(["seed", "bin"])["distance"].mean().reset_index()


def training_summary(m):
    rows = []
    for seed, g in binned(m).groupby("seed"):
        row = {"seed": seed}
        for t in TARGETS:
            hit = g[g["distance"] >= t]
            row[f"steps_to_{t}m"] = hit["bin"].min() if len(hit) else np.nan
        last = g[g["bin"] > g["bin"].max() - FINAL_WINDOW]
        row["final_train_distance"] = last["distance"].mean()
        rows.append(row)
    return pd.DataFrame(rows).set_index("seed")


def eval_summary(base):
    ep = pd.read_csv(base / "episodes.csv")
    ep["seed"] = BASE_SEED + (ep["run"] - 1) * 1000
    return ep.groupby("seed").agg(
        eval_distance=("max_distance_proxy_m", "mean"),
        eval_steps=("episode_length", "mean"),
        eval_success=("ending", lambda s: (s == "success_proxy").mean()),
    )


def main():
    base_m, rew_m = load_monitor(BASELINE_DIR), load_monitor(REWARD_DIR)
    table = pd.concat({
        "baseline": training_summary(base_m).join(eval_summary(BASELINE_DIR)),
        "shaped": training_summary(rew_m).join(eval_summary(REWARD_DIR)),
    }, names=["reward"]).reset_index().sort_values(["seed", "reward"])
    pd.set_option("display.width", 200)
    print(table.round(2).to_string(index=False))

    shared = sorted(set(base_m["seed"]) & set(rew_m["seed"]))
    paired = table[table["seed"].isin(shared)].pivot(index="seed", columns="reward")
    diff = (paired.xs("shaped", axis=1, level=1) - paired.xs("baseline", axis=1, level=1))
    print("\nShaped minus baseline, same seeds (negative steps_to_* = shaping reached the target sooner):")
    print(diff.round(2).to_string())
    print("\nWith only a few seeds, report each run; do not claim statistical significance.")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT_DIR / f"comparison_{ALGO}.csv", index=False)

    plt.figure(figsize=(10, 5))
    for i, seed in enumerate(sorted(set(base_m["seed"]) | set(rew_m["seed"]))):
        color = f"C{i}"
        for name, m, style in (("baseline", base_m, "--"), ("shaped", rew_m, "-")):
            g = binned(m)
            g = g[g["seed"] == seed]
            if len(g):
                plt.plot(g["bin"], g["distance"], style, color=color, label=f"seed {seed} {name}")
    plt.xlabel("Training steps")
    plt.ylabel("Distance in training episodes (m)")
    plt.title(f"{ALGO.upper()} - baseline (dashed) vs shaped reward (solid)")
    plt.grid()
    plt.legend(fontsize=8)
    plt.savefig(OUT_DIR / f"comparison_{ALGO}.png", dpi=150)
    plt.close()
    print(f"\nSaved {OUT_DIR / f'comparison_{ALGO}.csv'} and {OUT_DIR / f'comparison_{ALGO}.png'}")


if __name__ == "__main__":
    main()