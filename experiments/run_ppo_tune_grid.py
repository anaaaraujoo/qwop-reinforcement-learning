import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

SEEDS = [10, 1010, 2010]
TRIAGE_TIMESTEPS = 200_000
RESULTS_ROOT = "results/ppo_tune"
MODELS_ROOT = "models/ppo_tune"

EXPERIMENTS = [
    # Referência (valores originais do PPOAgent)
    {
        "exp_name": "baseline",
        "args": [],
    },
    # Análise de sensibilidade (um parâmetro de cada vez)
    {
        "exp_name": "sens_lr_1e4",
        "args": ["--learning-rate", "0.0001"],
    },
    {
        "exp_name": "sens_lr_5e4",
        "args": ["--learning-rate", "0.0005"],
    },
    {
        "exp_name": "sens_ent_0001",
        "args": ["--ent-coef", "0.001"],
    },
    {
        "exp_name": "sens_ent_005",
        "args": ["--ent-coef", "0.05"],
    },
    {
        "exp_name": "sens_clip_02",
        "args": ["--clip-range", "0.2"],
    },
    {
        "exp_name": "sens_epochs_2",
        "args": ["--n-epochs", "2"],
    },
    # Combinações candidatas de tuning
    {
        "exp_name": "lr_1e4_ent_0001",
        "args": [
            "--learning-rate", "0.0001",
            "--ent-coef", "0.001",
        ],
    },
    {
        "exp_name": "lr_5e4_clip_02",
        "args": [
            "--learning-rate", "0.0005",
            "--clip-range", "0.2",
        ],
    },
]


def _extract_distance_series(df: pd.DataFrame) -> pd.Series | None:
    for col in ("distance", "info_distance", "final_distance", "dist"):
        if col in df.columns:
            s = pd.to_numeric(df[col], errors="coerce").dropna()
            if not s.empty:
                return s
    return None


def summarize_results(results_root: Path) -> None:
    out_dir = results_root / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    run_rows = []
    for csv_path in sorted(results_root.glob("*/*/train.monitor.csv")):
        seed_dir = csv_path.parent
        exp_name = seed_dir.parent.name
        seed_name = seed_dir.name

        df = pd.read_csv(csv_path, comment="#")
        if df.empty:
            continue

        last100 = df.tail(100)
        phase = "final_500k" if exp_name.startswith("final_") else "triage_200k"
        if exp_name.startswith("sens_"):
            phase = "sensitivity_200k"

        cfg_path = seed_dir / "tune_config.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}

        dist_all = _extract_distance_series(df)
        dist_last100 = _extract_distance_series(last100)

        row = {
            "phase": phase,
            "exp": exp_name,
            "seed": seed_name,
            "learning_rate": cfg.get("learning_rate"),
            "ent_coef": cfg.get("ent_coef"),
            "clip_range": cfg.get("clip_range"),
            "n_epochs": cfg.get("n_epochs"),
            "gamma": cfg.get("gamma"),
            "gae_lambda": cfg.get("gae_lambda"),
            "episodes": len(df),
            "total_steps": int(df["l"].sum()),
            "rew_all_mean": round(float(df["r"].mean()), 2),
            "last100_mean": round(float(last100["r"].mean()), 2),
            "last100_std": round(float(last100["r"].std()), 2),
            "last100_min": round(float(last100["r"].min()), 2),
            "last100_max": round(float(last100["r"].max()), 2),
            "rew_max": round(float(df["r"].max()), 2),
            "len_last100_mean": round(float(last100["l"].mean()), 2),
        }
        if dist_all is not None:
            row["dist_max"] = round(float(dist_all.max()), 2)
        if dist_last100 is not None:
            row["last100_dist_mean"] = round(float(dist_last100.mean()), 2)

        run_rows.append(row)

    if not run_rows:
        print("Nenhum train.monitor.csv encontrado para resumir.", flush=True)
        return

    df_runs = pd.DataFrame(run_rows)
    runs_csv = out_dir / "ppo_runs_detailed.csv"
    df_runs.to_csv(runs_csv, index=False)

    agg_spec = {
        "n_seeds": ("seed", "count"),
        "avg_episodes": ("episodes", "mean"),
        "avg_steps": ("total_steps", "mean"),
        "rew_all_mean_avg": ("rew_all_mean", "mean"),
        "last100_mean_avg": ("last100_mean", "mean"),
        "last100_mean_std_seeds": ("last100_mean", "std"),
        "last100_std_within_avg": ("last100_std", "mean"),
        "rew_max_avg": ("rew_max", "mean"),
        "rew_max_best": ("rew_max", "max"),
        "len_last100_avg": ("len_last100_mean", "mean"),
    }
    if "dist_max" in df_runs.columns and df_runs["dist_max"].notna().any():
        agg_spec["dist_max_best"] = ("dist_max", "max")
    if "last100_dist_mean" in df_runs.columns and df_runs["last100_dist_mean"].notna().any():
        agg_spec["last100_dist_avg"] = ("last100_dist_mean", "mean")

    df_summary = (
        df_runs.groupby(["phase", "exp"], as_index=False)
        .agg(**agg_spec)
        .round(2)
        .sort_values("last100_mean_avg", ascending=False)
    )
    summary_csv = out_dir / "ppo_sensitivity_summary.csv"
    df_summary.to_csv(summary_csv, index=False)

    print(f"\nResumos guardados em: {runs_csv} e {summary_csv}", flush=True)
    print(df_summary.to_string(index=False), flush=True)


def main() -> None:
    for exp in EXPERIMENTS:
        for seed in SEEDS:
            cmd = [
                sys.executable,
                "-m",
                "experiments.ppo_tune",
                "--exp-name", exp["exp_name"],
                "--seed", str(seed),
                "--total-timesteps", str(TRIAGE_TIMESTEPS),
                "--results-root", RESULTS_ROOT,
                "--models-root", MODELS_ROOT,
                *exp["args"],
            ]
            print("A correr:", " ".join(cmd), flush=True)
            subprocess.run(cmd, check=True)

    summarize_results(Path(RESULTS_ROOT))


if __name__ == "__main__":
    main()