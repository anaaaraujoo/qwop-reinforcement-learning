from pathlib import Path
from experiments.utils import (run_experiments, save_results, plot_results,
                               plot_training_curves, plot_diagnostics)
from agents.dqn_agent import DQNAgent

N_RUNS = 3                    # raise to 10 once training is known to work
N_EPISODES = 10               # evaluation episodes per run, after training
MAX_STEPS = 1000              # per episode, in training and evaluation
BASE_SEED = 10
TOTAL_TIMESTEPS = 1_000_000   # training steps per run

BROWSER_PATH = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
DRIVER_PATH = Path(r"C:\Users\franc\.cache\selenium\chromedriver\win64\158.0.8127.91\chromedriver.exe")

OUTPUT_DIR = Path("results/dqn")
PLOTS_DIR = OUTPUT_DIR / "plots"
MODELS_DIR = Path("models/dqn")   # final trained models

def create_dqn_agent(env, seed):
    seed_dir = OUTPUT_DIR / f"seed_{seed}"
    agent = DQNAgent(env, seed, log_dir=seed_dir)
    agent.train(total_timesteps=TOTAL_TIMESTEPS)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    agent.save(MODELS_DIR / f"dqn_seed_{seed}")  # writes a .zip file
    return agent

def main():
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    episodes, steps = run_experiments(
        new_agent=create_dqn_agent, n_runs=N_RUNS, base_seed=BASE_SEED,
        output_dir=OUTPUT_DIR, n_episodes=N_EPISODES, browser_path=BROWSER_PATH,
        driver_path=DRIVER_PATH, max_steps=MAX_STEPS)
    save_results(episodes, steps, OUTPUT_DIR, N_EPISODES, BASE_SEED, "DQN")
    plot_results(episodes, steps, PLOTS_DIR, N_RUNS, agent_name="DQN")
    plot_training_curves(OUTPUT_DIR, PLOTS_DIR)
    plot_diagnostics(OUTPUT_DIR, PLOTS_DIR)

if __name__ == "__main__":
    main()