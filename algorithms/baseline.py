import gymnasium as gym
import qwop_gym
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import json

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

# Game and environment engine
def create_environment():
    env = gym.make("QWOP-v1", browser=str(BROWSER_PATH), driver=str(DRIVER_PATH), game_in_browser=False, render_mode=None)
    return env

def run_random_agent(env, n_episodes, run_seed, run_id):
    episode_results = []
    step_results = []
    env.action_space.seed(run_seed)

    for episode in range(n_episodes):
        episode_seed = run_seed + episode # always different
        print(f"\nStarting episode {episode + 1}/{n_episodes}")
        observation, info = env.reset(seed=episode_seed)

        max_distance = 0.0
        total_reward = 0.0

        cumulative_reward = 0.0
        episode_length = 0

        terminated = False
        truncated = False

        for step in range(MAX_STEPS):
            # Select random action and interact with environment
            action = env.action_space.sample()
            observation, reward, terminated, truncated, info = (env.step(action))

            # Update metrics
            total_reward += reward
            cumulative_reward += reward
            episode_length += 1
            distance = info["distance"]
            max_distance = max(max_distance, distance)

            # Save timestep information
            step_results.append({
                "episode": episode + 1,
                "step": step + 1,
                "action": int(action),
                "reward": float(reward),
                "cumulative_reward": float(cumulative_reward),
                "torso_x_proxy_m": float(distance)
            })

            if terminated or truncated:
                break

        # Determine episode ending
        if truncated:
            ending = "truncated"
        elif terminated and max_distance >= 100:
            ending = "success_proxy"
        elif terminated:
            ending = "terminated_fall_or_failure"
        else:
            ending = "max_steps_reached"

        # Save episode information
        episode_results.append({
            "run": run_id,
            "run_seed": run_seed,
            "episode": episode + 1,
            "episode_seed": episode_seed,
            "total_reward": float(total_reward),
            "max_distance_proxy_m": float(max_distance),
            "episode_length": episode_length,
            "terminated": bool(terminated),
            "truncated": bool(truncated),
            "ending": ending
        })

        print(
            f"Reward: {total_reward:.2f} | "
            f"Max distance proxy: {max_distance:.2f} m | "
            f"Steps: {episode_length} | "
            f"Ending: {ending}"
        )
    return pd.DataFrame(episode_results), pd.DataFrame(step_results)

def run_experiments():
    # Execute independent experiments using different seeds
    all_episodes = []
    all_steps = []

    for run_id in range(1, N_RUNS + 1):
        run_seed = BASE_SEED + (run_id - 1) * 1000

        print("\n" + "=" * 60)
        print(f"STARTING RUN {run_id}/{N_RUNS} | SEED: {run_seed}")
        print("=" * 60)

        # A fresh environment is created for every independent run.
        env = create_environment()
        try:
            episodes, steps = run_random_agent(env=env, run_id=run_id, run_seed=run_seed, n_episodes=N_EPISODES)
        finally:
            env.close()
        all_episodes.append(episodes)
        all_steps.append(steps)

        # Save each run immediately
        run_dir = OUTPUT_DIR / f"run_{run_id:02d}"
        run_dir.mkdir(parents=True, exist_ok=True)
        episodes.to_csv(run_dir / "episodes.csv", index=False)
        steps.to_csv(run_dir / "steps.csv", index=False)

    episodes = pd.concat(all_episodes, ignore_index=True)
    steps = pd.concat(all_steps, ignore_index=True)

    return episodes, steps


def save_results(episodes, steps):
    episodes.to_csv(OUTPUT_DIR / "episodes.csv", index=False)
    steps.to_csv(OUTPUT_DIR / "steps.csv", index=False)
    metrics = ["total_reward", "max_distance_proxy_m", "episode_length"]

    run_summary = episodes.groupby("run")[metrics].agg(["mean", "std"])
    run_summary.columns = [
        f"{metric}_{stat}" for metric, stat in run_summary.columns
    ]
    run_summary = run_summary.reset_index()
    run_summary.to_csv(OUTPUT_DIR / "run_summary.csv", index=False)

    # Overall statistics are calculated across all episodes.
    overall_summary = {
        "agent": "Random",
        "number_of_independent_runs": int(episodes["run"].nunique()),
        "episodes_per_run": N_EPISODES,
        "total_number_of_episodes": len(episodes),
        "base_seed": BASE_SEED,
        "mean_reward": float(episodes["total_reward"].mean()),
        "std_reward": float(episodes["total_reward"].std()),
        "mean_max_distance_proxy_m": float(
            episodes["max_distance_proxy_m"].mean()
        ),
        "std_max_distance_proxy_m": float(
            episodes["max_distance_proxy_m"].std()
        ),
        "mean_episode_length": float(episodes["episode_length"].mean()),
        "std_episode_length": float(episodes["episode_length"].std()),
    }

    with open(OUTPUT_DIR / "summary.json", "w") as file:
        json.dump(overall_summary, file, indent=4)

    print("\nOVERALL SUMMARY")
    for metric, value in overall_summary.items():
        print(f"{metric}: {value}")

    print("\nRUN-LEVEL SUMMARY")
    print(run_summary.to_string(index=False))


def plot_results(episodes, steps):
    # 1. Mean reward per episode index, averaged across runs.
    reward_by_episode = episodes.pivot(
        index="episode", columns="run", values="total_reward"
    )
    mean_reward = reward_by_episode.mean(axis=1)
    std_reward = reward_by_episode.std(axis=1)

    plt.figure(figsize=(10, 5))
    plt.plot(mean_reward.index, mean_reward.values, label="Mean across runs")
    plt.fill_between(
        mean_reward.index,
        mean_reward - std_reward,
        mean_reward + std_reward,
        alpha=0.2,
        label="±1 standard deviation",
    )
    plt.xlabel("Episode")
    plt.ylabel("Total reward")
    plt.title("Random Agent - Mean Episode Reward Across Independent Runs")
    plt.grid()
    plt.legend()
    plt.savefig(PLOTS_DIR / "mean_episode_rewards.png")
    plt.close()

    # 2. Mean maximum distance per episode index.
    distance_by_episode = episodes.pivot(
        index="episode", columns="run", values="max_distance_proxy_m"
    )
    mean_distance = distance_by_episode.mean(axis=1)
    std_distance = distance_by_episode.std(axis=1)

    plt.figure(figsize=(10, 5))
    plt.plot(mean_distance.index, mean_distance.values, label="Mean across runs")
    plt.fill_between(
        mean_distance.index,
        mean_distance - std_distance,
        mean_distance + std_distance,
        alpha=0.2,
        label="±1 standard deviation",
    )
    plt.xlabel("Episode")
    plt.ylabel("Maximum forward displacement (m)")
    plt.title("Random Agent - Mean Maximum Distance Across Runs")
    plt.grid()
    plt.legend()
    plt.savefig(PLOTS_DIR / "mean_episode_distances.png")
    plt.close()

    # 3. Distribution of mean reward across independent runs.
    run_mean_rewards = episodes.groupby("run")["total_reward"].mean()
    plt.figure(figsize=(10, 5))
    plt.bar(run_mean_rewards.index, run_mean_rewards.values)
    plt.xlabel("Independent run")
    plt.ylabel("Mean episode reward")
    plt.title("Random Agent - Mean Reward per Independent Run")
    plt.xticks(range(1, N_RUNS + 1))
    plt.grid(axis="y")
    plt.savefig(PLOTS_DIR / "run_mean_rewards.png")
    plt.close()

    # 4. Distribution of mean maximum distance across runs.
    run_mean_distances = episodes.groupby("run")["max_distance_proxy_m"].mean()
    plt.figure(figsize=(10, 5))
    plt.bar(run_mean_distances.index, run_mean_distances.values)
    plt.xlabel("Independent run")
    plt.ylabel("Mean maximum distance (m)")
    plt.title("Random Agent - Mean Distance per Independent Run")
    plt.xticks(range(1, N_RUNS + 1))
    plt.grid(axis="y")
    plt.savefig(PLOTS_DIR / "run_mean_distances.png")
    plt.close()

    # 5. Episode length distribution across runs.
    plt.figure(figsize=(10, 5))
    for run_id, run_data in episodes.groupby("run"):
        plt.plot(run_data["episode"], run_data["episode_length"], alpha=0.6, label=f"Run {run_id}")
    plt.xlabel("Episode")
    plt.ylabel("Number of steps")
    plt.title("Random Agent - Episode Length Across Runs")
    plt.grid()
    plt.legend()
    plt.savefig(PLOTS_DIR / "episode_lengths_by_run.png")
    plt.close()

    # 6. Average reward at each timestep across all runs and episodes.
    mean_step_reward = steps.groupby("step")["reward"].mean()
    plt.figure(figsize=(10, 5))
    plt.plot(mean_step_reward.index, mean_step_reward.values)
    plt.xlabel("Step")
    plt.ylabel("Mean reward")
    plt.title("Random Agent - Average Reward per Timestep")
    plt.grid()
    plt.savefig(PLOTS_DIR / "mean_step_reward.png")
    plt.close()

def main():
    episodes, steps = run_experiments()
    save_results(episodes, steps)
    plot_results(episodes, steps)

if __name__ == "__main__":
    main()