"""Train agents on the custom QWOP environment. The cramp is never observed.

Run from the repository root, for example:

    uv run python -m experiments.train_custom --algo ppo
    uv run python -m experiments.train_custom --algo ppo ppo_stack recurrent_ppo qrdqn
    uv run python -m experiments.train_custom --algo ppo --train-env vanilla
    uv run python -m experiments.train_custom --algo ppo --train-env no_cramp   # random body, never a cramp
    uv run python -m experiments.train_custom --algo ppo --observation hidden_all

Hyperparameters can be changed from the command line. Give every variant a --tag,
so that it gets its own folders and never replaces the default runs:

    uv run python -m experiments.train_custom --algo ppo --tag lr1e-4 --set learning_rate=1e-4
    uv run python -m experiments.train_custom --algo ppo --tag lrlinear --set learning_rate=linear:3e-4
    uv run python -m experiments.train_custom --algo ppo --tag small --set policy_kwargs.net_arch=[64,64] ent_coef=0.02

Outputs (RUN = <train-env>-<observation>, plus -<tag> if there is a tag):
    models/custom/RUN/<algo>_seed_<seed>.zip   final model (+ .json with its settings)
    results/custom/RUN/<algo>/seed_<seed>/     training logs, checkpoints, plots
"""
import argparse
import ast
import importlib.util
import json
import platform
from pathlib import Path

import sb3_contrib
import stable_baselines3
from stable_baselines3.common.callbacks import CheckpointCallback

from experiments.custom_common import (ALGORITHMS, MAX_STEPS, OBSERVATIONS,
                                       TRAIN_ENVS, LinearSchedule, make_vec_env)

DEFAULT_SEEDS = [10, 1010, 2010]  # same seeds as the other experiments


def run_name(train_env, observation, tag=None):
    return f"{train_env}-{observation}" + (f"-{tag}" if tag else "")


def parse_overrides(algo, pairs):
    """Turns ["learning_rate=1e-4", "policy_kwargs.net_arch=[64,64]"] into a dict of
    hyperparameters for `algo`. "linear:3e-4" is a learning rate that decays to 0.
    Unknown names are an error (a typo would otherwise be ignored silently)."""
    defaults = ALGORITHMS[algo]["kwargs"]
    out = {}
    for pair in pairs or []:
        if "=" not in pair:
            raise SystemExit(f"--set expects name=value, got {pair!r}")
        name, text = pair.split("=", 1)
        if text.startswith("linear:"):
            value = LinearSchedule(text.split(":", 1)[1])
        else:
            try:
                value = ast.literal_eval(text)
            except (ValueError, SyntaxError):
                value = text  # a plain word, e.g. a string option
        if "." in name:  # nested: policy_kwargs.net_arch
            top, sub = name.split(".", 1)
            if top != "policy_kwargs":
                raise SystemExit(f"--set: only policy_kwargs can be nested, got {name!r}")
            nested = out.setdefault("policy_kwargs", dict(defaults.get("policy_kwargs", {})))
            nested[sub] = value
        else:
            if name not in defaults:
                raise SystemExit(f"--set: {name!r} is not a hyperparameter of {algo}. "
                                 f"Choose from: {', '.join(sorted(defaults))}")
            out[name] = value
    return out


def train_one(algo, seed, observation, train_env, timesteps, results_dir,
              models_dir, checkpoint_freq=50_000, overwrite=False,
              base_factory=None, overrides=None, tag=None):
    """Trains one agent and saves it. Returns the path of the model file."""
    spec = ALGORITHMS[algo]
    name = run_name(train_env, observation, tag)
    run_dir = Path(results_dir) / name / algo / f"seed_{seed}"
    model_path = Path(models_dir) / name / f"{algo}_seed_{seed}"

    if model_path.with_suffix(".zip").exists() and not overwrite:
        raise FileExistsError(f"{model_path}.zip exists. Use --overwrite to replace it.")
    run_dir.mkdir(parents=True, exist_ok=True)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    (run_dir / "episodes.csv").unlink(missing_ok=True)  # the wrapper appends

    hyperparameters = {**spec["kwargs"], **(overrides or {})}
    meta = dict(
        algo=algo, observation=observation, train_env=train_env, tag=tag,
        overrides={k: str(v) for k, v in (overrides or {}).items()},
        n_stack=spec["n_stack"], seed=seed, max_episode_steps=MAX_STEPS,
        timesteps_requested=timesteps, hyperparameters=hyperparameters,
        versions=dict(python=platform.python_version(),
                      stable_baselines3=stable_baselines3.__version__,
                      sb3_contrib=sb3_contrib.__version__),
    )
    checkpoint_dir = run_dir / "checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)
    # lets eval_custom.py read the settings of checkpoints too
    (checkpoint_dir / "meta.json").write_text(json.dumps(meta, indent=2, default=str))

    venv = make_vec_env(
        observation, spec["n_stack"], monitor_path=str(run_dir / "train"),
        base_factory=base_factory, log_path=run_dir / "episodes.csv",
        **TRAIN_ENVS[train_env])
    tensorboard = importlib.util.find_spec("tensorboard") is not None
    model = spec["cls"](
        spec["policy"], venv, seed=seed, device="cpu", verbose=1,
        tensorboard_log=str(run_dir / "tb") if tensorboard else None,
        **hyperparameters)
    checkpoints = CheckpointCallback(
        save_freq=checkpoint_freq, save_path=str(checkpoint_dir), name_prefix=algo)

    try:
        model.learn(total_timesteps=timesteps, callback=checkpoints)
    finally:  # also keeps the model if training is interrupted with Ctrl+C
        model.save(model_path)
        meta["timesteps_done"] = model.num_timesteps
        model_path.with_suffix(".json").write_text(json.dumps(meta, indent=2, default=str))
        venv.close()
    return model_path.with_suffix(".zip")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--algo", nargs="+", choices=ALGORITHMS, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--timesteps", type=int, default=1_000_000)
    parser.add_argument("--observation", choices=OBSERVATIONS, default="hidden_cramp")
    parser.add_argument("--train-env", choices=TRAIN_ENVS, default="randomised")
    parser.add_argument("--results-dir", default="results/custom")
    parser.add_argument("--models-dir", default="models/custom")
    parser.add_argument("--checkpoint-freq", type=int, default=50_000)
    parser.add_argument("--set", nargs="+", default=[], metavar="NAME=VALUE",
                        help="change hyperparameters, e.g. learning_rate=1e-4 "
                             "(use together with --tag)")
    parser.add_argument("--tag", help="name of this variant; adds it to the folder names")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    if args.set and not args.tag:
        raise SystemExit("--set needs --tag, so that the variant does not mix with the default runs")
    name = run_name(args.train_env, args.observation, args.tag)

    for algo in args.algo:
        overrides = parse_overrides(algo, args.set)
        for seed in args.seeds:
            print(f"\n=== {algo} | seed {seed} | {name} | {overrides or 'default settings'} ===")
            train_one(algo, seed, args.observation, args.train_env, args.timesteps,
                      args.results_dir, args.models_dir, args.checkpoint_freq,
                      args.overwrite, overrides=overrides, tag=args.tag)
        if not args.no_plots:
            from experiments.utils import plot_training_curves  # needs matplotlib
            algo_dir = Path(args.results_dir) / name / algo
            plots_dir = algo_dir / "plots"
            plots_dir.mkdir(exist_ok=True)
            plot_training_curves(algo_dir, plots_dir)


if __name__ == "__main__":
    main()
