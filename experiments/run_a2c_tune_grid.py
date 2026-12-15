import subprocess
import sys
from pathlib import Path

import pandas as pd

SEEDS = [10, 1010, 2010]
TRIAGE_TIMESTEPS = 200_000
RESULTS_ROOT = "results/a2c_tune"
MODELS_ROOT = "models/a2c_tune"

EXPERIMENTS = [
    # Referência (valores originais do A2CAgent)
    {
        "exp_name": "baseline",
        "args": [],
    },
    # Análise de sensibilidade (um parâmetro de cada vez)
    {
        "exp_name": "sens_lr_5e5",
        "args": ["--learning-rate", "0.00005"],
    },
    {
        "exp_name": "sens_lr_3e4",
        "args": ["--learning-rate", "0.0003"],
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
        "exp_name": "sens_gamma_098",
        "args": ["--gamma", "0.98"],
    },
    {
        "exp_name": "sens_gae_090",
        "args": ["--gae-lambda", "0.90"],
    },
    # Combinações candidatas de tuning
    {
        "exp_name": "lr_3e4_ent_003",
        "args": [
            "--learning-rate", "0.0003",
            "--ent-coef", "0.03",
        ],
    },
    {
        "exp_name": "lr_5e5_ent_0001",
        "args": [
            "--learning-rate", "0.00005",
            "--ent-coef", "0.001",
        ],
    },
]


def _infer_phase(exp_name: str, avg_steps: float) -> str:
    if exp_name.startswith("final_"):
        return "final_500k" if avg_steps >= 350_000 else "final_long"
    if exp_name.startswith("sens_"):
        return "sensitivity_200k"
    return "triage_200k"


def generate_summaries(results_root: str = RESULTS_ROOT) -> None:
    root = Path(results_root)
    records = []

    for csv_path in sorted(root.glob("*/*/train.monitor.csv")):
        seed_name = csv_path.parent.name
        exp_name = csv_path.parent.parent.name
        if exp_name == "analysis":
            continue

        df = pd.read_csv(csv_path, comment="#")
        if df.empty or "r" not in df.columns or "l" not in df.columns:
            continue

        last100 = df.tail(100)
        total_steps = int(df["l"].sum())
        max_dist = float(df["distance"].max()) if "distance" in df.columns else None
        last100_dist_mean = (
            float(last100["distance"].mean()) if "distance" in df.columns else None
        )

        row = {
            "exp": exp_name,
            "seed": seed_name,
            "episodes": int(len(df)),
            "total_steps": total_steps,
            "rew_all_mean": float(df["r"].mean()),
            "last100_mean": float(last100["r"].mean()),
            "last100_std": float(last100["r"].std()) if len(last100) > 1 else 0.0,
            "last100_min": float(last100["r"].min()),
            "last100_max": float(last100["r"].max()),
            "rew_max": float(df["r"].max()),
            "len_last100_mean": float(last100["l"].mean()),
        }
        if max_dist is not None:
            row["dist_max"] = max_dist
        if last100_dist_mean is not None:
            row["last100_dist_mean"] = last100_dist_mean

        records.append(row)

    if not records:
        print("Sem ficheiros train.monitor.csv válidos para gerar resumo do A2C.")
        return

    df_runs = pd.DataFrame(records)
    analysis_dir = root / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)

    detailed_path = analysis_dir / "a2c_runs_detailed.csv"
    df_runs.to_csv(detailed_path, index=False)

    agg_dict = {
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
    if "dist_max" in df_runs.columns:
        agg_dict["dist_max_best"] = ("dist_max", "max")
    if "last100_dist_mean" in df_runs.columns:
        agg_dict["last100_dist_avg"] = ("last100_dist_mean", "mean")

    summary = (
        df_runs.groupby("exp", as_index=False)
        .agg(**agg_dict)
    )
    summary.insert(
        0,
        "phase",
        [
            _infer_phase(exp, steps)
            for exp, steps in zip(summary["exp"], summary["avg_steps"])
        ],
    )
    summary = summary.sort_values("last100_mean_avg", ascending=False).round(2)

    summary_path = analysis_dir / "a2c_sensitivity_summary.csv"
    summary.to_csv(summary_path, index=False)

    print(f"Resumos guardados em: {detailed_path} e {summary_path}", flush=True)
    print(summary.to_string(index=False), flush=True)


def main() -> None:
    for exp in EXPERIMENTS:
        for seed in SEEDS:
            cmd = [
                sys.executable,
                "-m",
                "experiments.a2c_tune",
                "--exp-name",
                exp["exp_name"],
                "--seed",
                str(seed),
                "--total-timesteps",
                str(TRIAGE_TIMESTEPS),
                "--results-root",
                RESULTS_ROOT,
                "--models-root",
                MODELS_ROOT,
                *exp["args"],
            ]
            print("A correr:", " ".join(cmd), flush=True)
            subprocess.run(cmd, check=True)

    generate_summaries(RESULTS_ROOT)


if __name__ == "__main__":
    main()