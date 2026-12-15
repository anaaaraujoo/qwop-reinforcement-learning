import argparse
import json
import multiprocessing as mp
import os
import traceback
import sys
from pathlib import Path

from dotenv import load_dotenv
from stable_baselines3.common.callbacks import BaseCallback

import agents.diagnosis.a2c_diagnosis as a2c_diag
from experiments.utils import create_environment


class _ModelDiagnosticsPathCallback(BaseCallback):
    """Garante que model.diagnostics_path fica apontado antes do primeiro update."""

    def __init__(self, diagnostics_path: Path, verbose: int = 0):
        super().__init__(verbose=verbose)
        self._diagnostics_path = str(diagnostics_path)

    def _on_training_start(self) -> None:
        if hasattr(self.model, "diagnostics_path"):
            self.model.diagnostics_path = self._diagnostics_path

    def _on_step(self) -> bool:
        if hasattr(self.model, "diagnostics_path") and not self.model.diagnostics_path:
            self.model.diagnostics_path = self._diagnostics_path
        return True


# Compatibilidade caso a versão local de a2c_diagnosis não exponha DiagnosticsCallback
if not hasattr(a2c_diag, "DiagnosticsCallback"):

    class _CompatDiagnosticsCallback(_ModelDiagnosticsPathCallback):
        def __init__(self, csv_path, seed=None, verbose: int = 0):
            super().__init__(diagnostics_path=Path(csv_path), verbose=verbose)

    a2c_diag.DiagnosticsCallback = _CompatDiagnosticsCallback  # type: ignore[attr-defined]

from agents.a2c_agent import A2CAgent  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Tuning e análise de sensibilidade isolada para A2C no QWOP."
    )
    parser.add_argument(
        "--exp-name",
        type=str,
        required=True,
        help="Nome da experiência (ex.: baseline, sens_lr_5e5, lr_3e4_ent_003)",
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
    parser.add_argument("--ent-coef", type=float, default=0.01)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)

    # Diretórios isolados para não misturar com outros resultados/modelos
    parser.add_argument("--results-root", type=str, default="results/a2c_tune")
    parser.add_argument("--models-root", type=str, default="models/a2c_tune")
    return parser.parse_args()


def apply_model_hyperparams(model, args: argparse.Namespace) -> None:
    model.learning_rate = args.learning_rate
    if hasattr(model, "lr_schedule"):
        model.lr_schedule = lambda _progress_remaining, lr=args.learning_rate: lr
    if hasattr(model, "policy") and hasattr(model.policy, "optimizer"):
        for group in model.policy.optimizer.param_groups:
            group["lr"] = args.learning_rate

    model.ent_coef = args.ent_coef
    model.gamma = args.gamma
    model.gae_lambda = args.gae_lambda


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
    agent = A2CAgent(env=env, seed=args.seed, log_dir=run_dir)
    if hasattr(agent.model, "diagnostics_path"):
        agent.model.diagnostics_path = str(run_dir / "diagnostics.csv")
    apply_model_hyperparams(agent.model, args)

    exit_code = 0
    try:
        agent.train(total_timesteps=args.total_timesteps)
    except BaseException:
        exit_code = 1
        traceback.print_exc(file=sys.stderr)
        raise
    finally:
        agent.save(str(models_dir / f"a2c_seed_{args.seed}.zip"))
        try:
            env.close()
        except Exception:
            pass
        if exit_code == 0:
            os._exit(0)


if __name__ == "__main__":
    try:
        mp.set_start_method("spawn", force=True)
    except RuntimeError:
        pass
    main()