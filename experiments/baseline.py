from pathlib import Path
from experiments.utils import run_experiments, save_results, plot_results
from agents.random_agent import RandomAgent

N_RUNS = 10
N_EPISODES = 150 # for a random baseline, this is enough to get a sense of their performance
MAX_STEPS = 5000
BASE_SEED = 10

BROWSER_PATH = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
DRIVER_PATH = Path(r"C:\Users\franc\.cache\selenium\chromedriver\win64\158.0.8127.91\chromedriver.exe")

OUTPUT_DIR = Path("results/random")
PLOTS_DIR = OUTPUT_DIR / "plots"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

def create_random_agent(env, seed):
    return RandomAgent(env.action_space)

def main():
    episodes, steps = run_experiments(new_agent=create_random_agent, n_runs=N_RUNS, base_seed=BASE_SEED, output_dir=OUTPUT_DIR, n_episodes=N_EPISODES, browser_path=BROWSER_PATH, driver_path=DRIVER_PATH, max_steps=MAX_STEPS)
    save_results(episodes, steps)
    plot_results(episodes, steps)

if __name__ == "__main__":
    main()