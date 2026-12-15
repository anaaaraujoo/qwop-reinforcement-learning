# Reward experiment.
# Hypothesis: calibrated potential-based shaping makes DQN reach 20 m and 50 m in fewer training steps than
# the baseline (same seeds, same budget). Judge by steps-to-distance, final distance and success rate
# (experiments/compare_reward.py), NOT by raw reward, which is not comparable between rewards.
import json
from pathlib import Path
from agents.a2c_agent import A2CAgent
from agents.dqn_agent import DQNAgent
from agents.ppo_agent import PPOAgent
from experiments.reward import QWOPRewardWrapper, calibrate, validate_calibration, check_potential
from experiments.utils import run_experiments, save_results, create_environment

N_RUNS = 3                      # seeds 10, 1010, 2010: the same seeds as the baseline runs
N_EPISODES = 3
MAX_STEPS = 1000
BASE_SEED = 10
TOTAL_TIMESTEPS = 1_000_000     # same budget as the baseline
GAMMA = 0.99                    # must equal the agents' gamma (DQN and PPO use 0.99; SB3's A2C default is also 0.99)
SCALE = 1.0                     # strength of the shaping term
ALGORITHMS_TO_RUN = ("DQN", "A2C", "PPO")    # add "PPO" / "A2C" if time allows
CHECK_POTENTIAL = True          # quick check on the real game before the long training

BROWSER_PATH = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
DRIVER_PATH = Path(r"C:\Users\franc\.cache\selenium\chromedriver\win64\158.0.8127.91\chromedriver.exe")
CALIBRATION_PATH = Path("reward_calibration.json")
ALGORITHMS = (
    (
        "A2C",
        A2CAgent,
        Path("results/reward/a2c"),
        Path("models/reward/a2c"),
    ),
    (
        "PPO",
        PPOAgent,
        Path("results/reward/ppo"),
        Path("models/reward/ppo"),
    ),
    (
        "DQN",
        DQNAgent,
        Path("results/reward/dqn"),
        Path("models/reward/dqn"),
    ),
)

def load_calibration():
    # Measured once from random play and reused; delete the file to calibrate again
    if not CALIBRATION_PATH.exists():
        print("Calibrating the reward (random play)...")
        env = create_environment(BROWSER_PATH, DRIVER_PATH, MAX_STEPS)
        try:
            calibrate(env, path=CALIBRATION_PATH)
        finally:
            env.close()
    calibration = json.loads(CALIBRATION_PATH.read_text())
    print("Reward calibration:", calibration)
    problems = validate_calibration(calibration)
    for problem in problems:
        print("CALIBRATION WARNING:", problem)
    if problems:
        raise SystemExit("Fix the calibration before training (see the warnings above).")
    return calibration

def sanity_check(calibration):
    env = create_environment(BROWSER_PATH, DRIVER_PATH, MAX_STEPS)
    try:
        result = check_potential(env, calibration)
    finally:
        env.close()
    if not result["ok"]:
        raise SystemExit("The potential does not separate standing from fallen - fix it before training.")

def run_algorithm(agent_name, agent_class, output_dir, model_dir, calibration):
    def create_agent(env, seed):
        seed_dir = output_dir / f"seed_{seed}"
        # Only the TRAINING environment gets the shaped reward. The evaluation in run_experiments keeps
        # using the raw env, so evaluation rewards stay comparable with the baselines.
        train_env = QWOPRewardWrapper(env, calibration, gamma=GAMMA, scale=SCALE)
        agent = agent_class(train_env, seed, log_dir=seed_dir)
        agent.train(total_timesteps=TOTAL_TIMESTEPS)

        model_dir.mkdir(parents=True, exist_ok=True)
        agent.save(model_dir / f"{agent_name.lower()}_seed_{seed}")
        return agent

    episodes, steps = run_experiments(
        new_agent=create_agent,
        n_runs=N_RUNS,
        base_seed=BASE_SEED,
        output_dir=output_dir,
        n_episodes=N_EPISODES,
        browser_path=BROWSER_PATH,
        driver_path=DRIVER_PATH,
        max_steps=MAX_STEPS,
    )
    save_results(
        episodes,
        steps,
        output_dir,
        N_EPISODES,
        BASE_SEED,
        agent_name,
    )

def main():
    calibration = load_calibration()
    if CHECK_POTENTIAL:
        sanity_check(calibration)
    for agent_name, agent_class, output_dir, model_dir in ALGORITHMS:
        if agent_name not in ALGORITHMS_TO_RUN:
            continue
        print(f"\nRunning {agent_name} with QWOPRewardWrapper")
        run_algorithm(agent_name, agent_class, output_dir, model_dir, calibration)

if __name__ == "__main__":
    main()