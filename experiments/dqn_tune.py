import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path

from dotenv import load_dotenv
from stable_baselines3.common.type_aliases import TrainFreq, TrainFrequencyUnit
from stable_baselines3.common.utils import get_linear_fn

from agents.dqn_agent import DQNAgent
from experiments.utils import create_environment


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Tuning isolado de hiperparâmetros para DQN no QWOP (cenário normal)."
    )
    parser.add_argument(
        "--exp-name",
        type=str,
        required=True,
        help="Nome da experiência (ex.: baseline, lr_3e4_exp03)",
    )
    parser.add_argument("--seed", type=int, default=10, help="Seed aleatória")
    parser.add_argument(
        "--total-timesteps",
        type=int,
        default=200_000,
        help="Total de timesteps de treino",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=1000,
        help="Máximo de passos por episódio",
    )

    # Hiperparâmetros aplicáveis diretamente a agent.model após instanciação
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--train-freq", type=int, default=4)
    parser.add_argument("--gradient-steps", type=int, default=1)
    parser.add_argument("--target-update-interval", type=int, default=2_000)
    parser.add_argument("--exploration-fraction", type=float, default=0.3)
    parser.add_argument("--exploration-final-eps", type=float, default=0.05)

    # Diretórios isolados para não misturar com ficheiros/resultados existentes
    parser.add_argument("--results-root", type=str, default="results/dqn_tune")
    parser.add_argument("--models-root", type=str, default="models/dqn_tune")
    return parser.parse_args()


def apply_model_hyperparams(model, args: argparse.Namespace) -> None:
    model.learning_rate = args.learning_rate
    if hasattr(model, "lr_schedule"):
        model.lr_schedule = lambda _progress_remaining, lr=args.learning_rate: lr
    if hasattr(model, "policy") and hasattr(model.policy, "optimizer"):
        for group in model.policy.optimizer.param_groups:
            group["lr"] = args.learning_rate

    model.gamma = args.gamma
    model.train_freq = TrainFreq(frequency=args.train_freq, unit=TrainFrequencyUnit.STEP)
    model.gradient_steps = args.gradient_steps
    model.target_update_interval = args.target_update_interval

    model.exploration_fraction = args.exploration_fraction
    model.exploration_final_eps = args.exploration_final_eps
    model.exploration_schedule = get_linear_fn(
        model.exploration_initial_eps,
        args.exploration_final_eps,
        args.exploration_fraction,
    )


def main() -> None:
    load_dotenv()
    args = parse_args()

    browser_path = os.environ.get("BROWSER_PATH", "")
    driver_path = os.environ.get("DRIVER_PATH", "")

    run_dir = Path(args.results_root) / args.exp_name / f"seed_{args.seed}"
    models_dir = Path(args.models_root) / args.exp_name

    run_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    (run_dir / "tune_config.json").write_text(
        json.dumps(vars(args), indent=2),
        encoding="utf-8",
    )

    env = create_environment(browser_path, driver_path, max_steps=args.max_steps)
    agent = DQNAgent(env=env, seed=args.seed, log_dir=run_dir)
    apply_model_hyperparams(agent.model, args)

    exit_code = 0
    try:
        agent.train(total_timesteps=args.total_timesteps)
    except Exception:
        exit_code = 1
        raise
    finally:
        agent.save(str(models_dir / f"dqn_seed_{args.seed}.zip"))
        try:
            env.close()
        finally:
            # Evita bloqueios no atexit do multiprocessing/Selenium ao encerrar o processo
            os._exit(exit_code)


if __name__ == "__main__":
    try:
        mp.set_start_method("spawn", force=True)
    except RuntimeError:
        pass
    main()