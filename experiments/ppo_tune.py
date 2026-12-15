import argparse
import json
import multiprocessing as mp
import os
import sys
import traceback
from pathlib import Path

from dotenv import load_dotenv

from agents.ppo_agent import PPOAgent
from experiments.utils import create_environment


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Tuning e análise de sensibilidade isolada para PPO no QWOP."
    )
    parser.add_argument(
        "--exp-name",
        type=str,
        required=True,
        help="Nome da experiência (ex.: baseline, sens_lr_1e4, sens_clip_02)",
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
    parser.add_argument("--learning-rate", type=float, default=2.5e-4)
    parser.add_argument("--ent-coef", type=float, default=0.01)
    parser.add_argument("--clip-range", type=float, default=0.1)
    parser.add_argument("--n-epochs", type=int, default=4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)

    # Diretórios isolados para não misturar com outros resultados/modelos
    parser.add_argument("--results-root", type=str, default="results/ppo_tune")
    parser.add_argument("--models-root", type=str, default="models/ppo_tune")
    return parser.parse_args()


def apply_model_hyperparams(model, args: argparse.Namespace) -> None:
    model.learning_rate = args.learning_rate
    if hasattr(model, "lr_schedule"):
        model.lr_schedule = lambda _progress_remaining, lr=args.learning_rate: float(lr)
    if hasattr(model, "policy") and hasattr(model.policy, "optimizer"):
        for group in model.policy.optimizer.param_groups:
            group["lr"] = args.learning_rate

    model.ent_coef = args.ent_coef
    model.n_epochs = args.n_epochs
    model.gamma = args.gamma
    model.gae_lambda = args.gae_lambda

    # No SB3, clip_range é chamado como schedule(progress_remaining) durante train()
    model.clip_range = lambda _progress_remaining, cr=args.clip_range: float(cr)
    if hasattr(model, "clip_range_schedule"):
        model.clip_range_schedule = lambda _progress_remaining, cr=args.clip_range: float(cr)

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
    agent = PPOAgent(env=env, seed=args.seed, log_dir=run_dir)
    if hasattr(agent.model, "diagnostics_path"):
        agent.model.diagnostics_path = str(run_dir / "diagnostics.csv")
    apply_model_hyperparams(agent.model, args)

    exit_code = 0
    try:
        agent.train(total_timesteps=args.total_timesteps)
    except BaseException:
        exit_code = 1
        traceback.print_exc(file=sys.stderr)
        sys.stderr.flush()
        raise
    finally:
        agent.save(str(models_dir / f"ppo_seed_{args.seed}.zip"))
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