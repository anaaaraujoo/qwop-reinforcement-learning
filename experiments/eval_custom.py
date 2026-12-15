"""Evaluate trained models on a fixed set of scenarios.

Every model plays the same scenarios with the same environment seed and a
deterministic policy (greedy for QR-DQN, most likely action for PPO), so
results are directly comparable. Run from the repository root:

    uv run python -m experiments.eval_custom --models "models/custom/*/*.zip"
    uv run python -m experiments.eval_custom --models "models/custom/*/*.zip" \\
        --scenarios nominal cramp_both --episodes 20

By default the policy is deterministic. --stochastic samples the actions instead,
as during training (QR-DQN: epsilon-greedy with its final epsilon); use it to check
whether a model that fails deterministically only fails because always taking the
most likely action is a poor policy for it.
Models without a settings file (part 1: trained on the ORIGINAL environment,
e.g. models/ppo and models/dqn) are assumed to see the plain 60 values
(hidden_all); the algorithm is taken from the file name:

    uv run python -m experiments.eval_custom --models "models/ppo/*.zip" "models/dqn/*.zip"

Baselines that need no training can be added to the same tables, so you can see
what a trained agent has to beat:

    uv run python -m experiments.eval_custom --models "models/custom/*/*.zip" \\
        --baselines random idle

"random" presses a random action at every step (one policy seed per entry in
--baseline-seeds, so it gets a confidence interval), "idle" never presses a key.

Outputs in --out: episodes.csv (one row per episode), summary.csv (mean and
95% confidence interval across training seeds) and plots/.
"""
import argparse
import glob
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.custom_common import ALGORITHMS, OBSERVATIONS, make_base_env, wrap_env

CRAMP_STEP = 100  # agent steps (= 400 game frames) before a forced cramp
EVAL_SEED = 12345  # held out: never used for training

# Scenarios are arguments of QWOPCustomWrapper. A forced cramp only happens if
# the runner is still up at CRAMP_STEP; the episodes table records whether it did.
_FORCED = dict(eval_mode=True, p_cramp=1, cramp_steps=(CRAMP_STEP, CRAMP_STEP))
SCENARIOS = {
    # no cramp
    "nominal": dict(eval_mode=True, p_cramp=0),
    "randomised": dict(p_cramp=0),  # training distribution, without cramps
    "hard_corner": dict(eval_mode=True, p_cramp=0,
                        fixed_params={"torque": 0.8, "mass": 1.1, "gravity": 1.3}),
    # cramp on an otherwise nominal body (factor 0.5, as in training)
    "cramp_left": dict(_FORCED, cramp_side=-1),
    "cramp_right": dict(_FORCED, cramp_side=1),
    "cramp_both": dict(_FORCED, cramp_side=0),
    # outside the training distribution
    "cramp_severe": dict(_FORCED, cramp_side=0, cramp_factor=0.2),
    "gravity_shift": dict(eval_mode=True, p_cramp=0, gravity_shift_step=150,
                          gravity_shift=1.4),
    # what the agent saw in training: random body, cramp in 30% of episodes
    "train_distribution": dict(),
}
METRICS = ["max_distance", "total_reward", "steps", "success", "fell", "cramp_happened"]

# two-sided 95% t critical values by degrees of freedom
_T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
        8: 2.306, 9: 2.262, 10: 2.228, 12: 2.179, 15: 2.131, 20: 2.086, 30: 2.042}


def t95(df):
    if df < 1:
        return float("nan")
    # use the nearest tabulated df at or below df: slightly wider, never too narrow
    return _T95[max(k for k in _T95 if k <= df)]


BASELINES = ("random", "idle")


class Baseline:
    """A policy that needs no training, with the predict() interface of a model."""

    def __init__(self, kind, n_actions, seed):
        assert kind in BASELINES
        self.kind, self.n_actions = kind, n_actions
        self.rng = np.random.default_rng(seed)

    def predict(self, obs, state=None, episode_start=None, deterministic=True):
        n = len(obs)
        if self.kind == "idle":  # action 0 is "no keys pressed"
            return np.zeros(n, dtype=np.int64), state
        return self.rng.integers(0, self.n_actions, size=n), state


def baseline_meta(kind, seed):
    return dict(algo=kind, observation="hidden_cramp", n_stack=1, train_env="baseline",
                seed=seed, train_steps=None, group=f"baseline/{kind}")


def evaluate_model(model, venv, n_episodes, seed, deterministic=True):
    """Plays n_episodes. Returns one dict per episode. The policy is deterministic
    (most likely action) unless deterministic=False (actions sampled, as in training)."""
    expected = getattr(getattr(model, "observation_space", None), "shape", None)
    if expected is not None and expected != venv.observation_space.shape:
        raise ValueError(
            f"Model expects observations of shape {expected} but "
            f"the environment gives {venv.observation_space.shape}. "
            "Check --observation (and the stack size).")
    if not deterministic and hasattr(model, "set_random_seed"):
        model.set_random_seed(seed)  # sampled actions: make them repeatable too
    venv.seed(seed)  # applied on the first reset only; later episodes keep going
    obs = venv.reset()
    state = None  # LSTM state, stays None for other algorithms
    starts = np.ones((venv.num_envs,), dtype=bool)
    rows, reward, best, steps = [], 0.0, 0.0, 0

    while len(rows) < n_episodes:
        action, state = model.predict(obs, state=state, episode_start=starts,
                                      deterministic=deterministic)
        obs, rewards, dones, infos = venv.step(action)
        info = infos[0]
        reward += float(rewards[0])
        best = max(best, float(info["distance"]))
        steps += 1
        starts = dones
        if dones[0]:
            truncated = bool(info.get("TimeLimit.truncated", False))
            success = bool(info.get("is_success", False))
            rows.append(dict(
                episode=len(rows) + 1, steps=steps, total_reward=reward,
                max_distance=best, final_distance=float(info["distance"]),
                game_time=float(info["time"]), success=success,
                truncated=truncated, fell=not truncated and not success,
                torque=info["torque"], mass=info["mass"], gravity=info["gravity"],
                cramp_at=info["cramp_at"], cramp_happened=bool(info["cramp_active"]),
                cramp_side=info["cramp_side"]))
            reward, best, steps = 0.0, 0.0, 0
    return rows


def read_meta(path, overrides):
    """Settings of a model: from its .json file, else from the command line."""
    path = Path(path)
    meta = {}
    for candidate in (path.with_suffix(".json"), path.parent / "meta.json"):
        if candidate.exists():
            meta = json.loads(candidate.read_text())
            break
    if not meta:  # a part 1 model: original environment, plain observations
        meta = dict(observation="hidden_all", train_env="original")
        print(f"{path}: no settings file, assuming an original-environment model")
    meta.update({k: v for k, v in overrides.items() if v is not None})
    if "algo" not in meta:  # e.g. ppo_seed_10.zip or ppo_50000_steps.zip
        for name in sorted(ALGORITHMS, key=len, reverse=True):
            if path.name.startswith(name + "_"):
                meta["algo"] = name
                break
        else:
            raise SystemExit(f"{path}: cannot tell the algorithm. Pass --algo.")
    meta.setdefault("n_stack", ALGORITHMS[meta["algo"]]["n_stack"])
    meta.setdefault("train_env", "unknown")
    if "seed" not in meta:
        found = re.search(r"seed_(\d+)", path.name)
        meta["seed"] = int(found.group(1)) if found else -1
    steps = re.search(r"_(\d+)_steps", path.name)  # checkpoint files
    meta["train_steps"] = int(steps.group(1)) if steps else meta.get("timesteps_done")
    tag = f"-{meta['tag']}" if meta.get("tag") else ""
    meta["group"] = f"{meta['train_env']}-{meta['observation']}{tag}/{meta['algo']}"
    return meta


def summarise(episodes):
    """Mean over episodes per training seed, then mean and 95% CI across seeds."""
    keys = ["group", "train_steps", "scenario"]
    episodes = episodes.fillna({"train_steps": -1})
    per_seed = episodes.groupby(keys + ["seed"])[METRICS].mean().reset_index()
    out = []
    for key, rows in per_seed.groupby(keys):
        row = dict(zip(keys, key), n_seeds=len(rows))
        for metric in METRICS:
            values = rows[metric].astype(float)
            sem = values.std(ddof=1) / np.sqrt(len(values)) if len(values) > 1 else np.nan
            row[metric] = values.mean()
            row[metric + "_ci95"] = t95(len(values) - 1) * sem
        out.append(row)
    return pd.DataFrame(out)


def plot_summary(summary, plots_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    final = summary[summary["train_steps"] == summary.groupby("group")["train_steps"].transform("max")]
    scenarios = list(dict.fromkeys(final["scenario"]))
    groups = list(dict.fromkeys(final["group"]))
    width = 0.8 / max(len(groups), 1)
    fig, ax = plt.subplots(figsize=(max(8, 1.6 * len(scenarios)), 5))
    for i, group in enumerate(groups):
        rows = final[final["group"] == group].set_index("scenario").reindex(scenarios)
        ax.bar(np.arange(len(scenarios)) + i * width, rows["max_distance"], width,
               yerr=rows["max_distance_ci95"].fillna(0), capsize=3, label=group)
    ax.set_xticks(np.arange(len(scenarios)) + width * (len(groups) - 1) / 2)
    ax.set_xticklabels(scenarios, rotation=30, ha="right")
    ax.set_ylabel("Max distance (m)")
    ax.set_title("Evaluation: mean over training seeds, 95% CI")
    ax.grid(axis="y")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(plots_dir / "max_distance_by_scenario.png")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="*", default=[], help="files or glob patterns")
    parser.add_argument("--baselines", nargs="+", choices=BASELINES, default=[],
                        help="untrained policies to evaluate alongside the models")
    parser.add_argument("--baseline-seeds", nargs="+", type=int, default=[10, 1010, 2010],
                        help="policy seeds of the random baseline (idle ignores them)")
    parser.add_argument("--scenarios", nargs="+", choices=SCENARIOS, default=list(SCENARIOS))
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=EVAL_SEED)
    parser.add_argument("--out", default="results/custom/eval")
    # override the settings of models (or fill them in when there is no settings file)
    parser.add_argument("--algo", choices=ALGORITHMS)
    parser.add_argument("--observation", choices=OBSERVATIONS)
    parser.add_argument("--train-env")
    parser.add_argument("--n-stack", type=int)
    parser.add_argument("--stochastic", action="store_true",
                        help="sample actions as in training instead of taking the most likely one "
                             "(the group names get '~sampled' added)")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()

    paths = sorted({p for pattern in args.models for p in glob.glob(pattern, recursive=True)
                    if p.endswith(".zip")})
    if not paths and not args.baselines:
        raise SystemExit("No .zip models found (and no --baselines given).")
    overrides = dict(algo=args.algo, observation=args.observation,
                     train_env=args.train_env, n_stack=args.n_stack)
    models = []
    for path in paths:
        meta = read_meta(path, overrides)
        models.append((path, meta, ALGORITHMS[meta["algo"]]["cls"].load(path, device="cpu")))
    if args.stochastic:
        for _, meta, _ in models:
            meta["group"] += "~sampled"
    for kind in args.baselines:
        for seed in (args.baseline_seeds if kind == "random" else args.baseline_seeds[:1]):
            models.append((kind, baseline_meta(kind, seed), None))
    print(f"{len(models)} policies, {len(args.scenarios)} scenarios, {args.episodes} episodes each")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    table = out / "episodes.csv"
    table.unlink(missing_ok=True)
    base = make_base_env()  # one browser, shared by every scenario
    try:
        for scenario in args.scenarios:
            for path, meta, model in models:
                venv = wrap_env(base, meta["observation"], meta["n_stack"], **SCENARIOS[scenario])
                policy = model
                if policy is None:  # a baseline; built here because it needs the action space
                    policy = Baseline(meta["algo"], venv.action_space.n, meta["seed"])
                rows = evaluate_model(policy, venv, args.episodes, args.seed,
                                      deterministic=not args.stochastic)
                frame = pd.DataFrame(rows).assign(
                    group=meta["group"], seed=meta["seed"], model=Path(path).name,
                    train_steps=meta["train_steps"], scenario=scenario)
                frame.to_csv(table, mode="a", header=not table.exists(), index=False)
                print(f"{scenario:>18} | {meta['group']:<38} seed {meta['seed']:>5} | "
                      f"max distance {frame['max_distance'].mean():6.1f} m | "
                      f"fell {frame['fell'].mean():.0%}")
    finally:
        base.close()

    summary = summarise(pd.read_csv(table))
    summary.to_csv(out / "summary.csv", index=False)
    print("\nMax distance (m), mean +- 95% CI across training seeds")
    # one seed (e.g. the idle baseline) has no confidence interval
    ci = summary["max_distance_ci95"].map(lambda v: "" if np.isnan(v) else f" +- {v:.1f}")
    summary["cell"] = summary["max_distance"].map("{:.1f}".format) + ci
    print(summary.pivot_table(index="scenario", columns="group", values="cell",
                              aggfunc="first").to_string())
    if not args.no_plots:
        plots = out / "plots"
        plots.mkdir(exist_ok=True)
        plot_summary(summary, plots)


if __name__ == "__main__":
    main()
