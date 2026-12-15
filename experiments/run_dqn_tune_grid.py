import json
from pathlib import Path
import subprocess
import sys
import pandas as pd

SEEDS = [10, 1010, 2010]
TRIAGE_TIMESTEPS = 200_000
RESULTS_ROOT = "results/dqn_tune"
MODELS_ROOT = "models/dqn_tune"

EXPERIMENTS = [
    {
        "exp_name": "baseline",
        "args": [],
    },
    {
        "exp_name": "lr_3e4_exp03",
        "args": [
            "--learning-rate", "0.0003",
            "--exploration-fraction", "0.3",
            "--exploration-final-eps", "0.05",
        ],
    },
    {
        "exp_name": "lr_5e5_exp05",
        "args": [
            "--learning-rate", "0.00005",
            "--exploration-fraction", "0.5",
            "--exploration-final-eps", "0.1",
        ],
    },
    {
        "exp_name": "lr_1e4_exp05",
        "args": [
            "--learning-rate", "0.0001",
            "--exploration-fraction", "0.5",
            "--exploration-final-eps", "0.1",
        ],
    },
    {
        "exp_name": "target_5000_gamma_0995",
        "args": [
            "--target-update-interval", "5000",
            "--gamma", "0.995",
        ],
    },
    {
        "exp_name": "target_1000_gamma_098",
        "args": [
            "--target-update-interval", "1000",
            "--gamma", "0.98",
        ],
    },
]


def write_dqn_summaries(results_root: str = RESULTS_ROOT) -> None:
    base_dir = Path(results_root)
    out_dir = base_dir / "analysis"
    run_rows = []

    for csv_path in sorted(base_dir.glob("*/*/train.monitor.csv")):
        seed_dir = csv_path.parent
        exp_name = seed_dir.parent.name
        seed_name = seed_dir.name

        df = pd.read_csv(csv_path, comment="#")
        if df.empty:
            continue

        last100 = df.tail(100)
        phase = "final_500k" if exp_name.startswith("final_") else "triage_200k"

        cfg_path = seed_dir / "tune_config.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}

        run_rows.append({
            "phase": phase,
            "exp": exp_name,
            "seed": seed_name,
            "learning_rate": cfg.get("learning_rate"),
            "gamma": cfg.get("gamma"),
            "target_update_interval": cfg.get("target_update_interval"),
            "exploration_fraction": cfg.get("exploration_fraction"),
            "exploration_final_eps": cfg.get("exploration_final_eps"),
            "episodes": len(df),
            "total_steps": int(df["l"].sum()),
            "rew_all_mean": round(float(df["r"].mean()), 2),
            "last100_mean": round(float(last100["r"].mean()), 2),
            "last100_std": round(float(last100["r"].std()), 2),
            "last100_min": round(float(last100["r"].min()), 2),
            "last100_max": round(float(last100["r"].max()), 2),
            "rew_max": round(float(df["r"].max()), 2),
            "len_last100_mean": round(float(last100["l"].mean()), 1),
        })

    if not run_rows:
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    df_runs = pd.DataFrame(run_rows)
    df_runs.to_csv(out_dir / "dqn_runs_detailed.csv", index=False)

    df_summary = (
        df_runs.groupby(["phase", "exp"], as_index=False)
        .agg(
            n_seeds=("seed", "count"),
            avg_episodes=("episodes", "mean"),
            avg_steps=("total_steps", "mean"),
            rew_all_mean_avg=("rew_all_mean", "mean"),
            last100_mean_avg=("last100_mean", "mean"),
            last100_mean_std_seeds=("last100_mean", "std"),
            last100_std_within_avg=("last100_std", "mean"),
            rew_max_avg=("rew_max", "mean"),
            rew_max_best=("rew_max", "max"),
            len_last100_avg=("len_last100_mean", "mean"),
        )
        .round(2)
    )
    df_summary.to_csv(out_dir / "dqn_sensitivity_summary.csv", index=False)


def main() -> None:
    for exp in EXPERIMENTS:
        for seed in SEEDS:
            cmd = [
                sys.executable,
                "-m",
                "experiments.dqn_tune",
                "--exp-name", exp["exp_name"],
                "--seed", str(seed),
                "--total-timesteps", str(TRIAGE_TIMESTEPS),
                "--results-root", RESULTS_ROOT,
                "--models-root", MODELS_ROOT,
                *exp["args"],
            ]
            print("A correr:", " ".join(cmd), flush=True)
            subprocess.run(cmd, check=True)

    write_dqn_summaries(RESULTS_ROOT)


if __name__ == "__main__":
    main()