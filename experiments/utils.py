import gymnasium as gym
import qwop_gym
import pandas as pd
import json
import matplotlib.pyplot as plt

def create_environment(browser_path, driver_path, max_steps=1000):
    return gym.make(
        "QWOP-v1",
        browser=str(browser_path),
        driver=str(driver_path),
        render_mode=None,
        game_in_browser=False,
        frames_per_step=4,        # one decision every 4 game frames
        reduced_action_set=True,  # 9 actions instead of 16
        max_episode_steps=max_steps,  # Gymnasium time limit -> truncated=True
    )

def run_agent(agent, env, n_episodes, run_seed, run_id, max_steps):
    episode_results = []
    step_results = []

    for episode in range(n_episodes):
        episode_seed = run_seed + episode
        print(
            f"\nRun {run_id} | "
            f"Starting episode {episode + 1}/{n_episodes}")

        observation, info = env.reset(seed=episode_seed)
        agent.reset(seed=episode_seed)

        max_distance = 0.0
        total_reward = 0.0
        cumulative_reward = 0.0
        episode_length = 0

        terminated = False
        truncated = False

        for step in range(max_steps):
            # Agent selects an action
            action = agent.act(observation)
            observation, reward, terminated, truncated, info = env.step(action)

            # Update metrics
            total_reward += reward
            cumulative_reward += reward
            episode_length += 1
            distance = info["distance"]
            max_distance = max(max_distance, distance)

            # Convert action to a CSV-compatible value
            action_record = (action.item() if hasattr(action, "item") else action)

            step_results.append({
                "run": run_id,
                "episode": episode + 1,
                "step": step + 1,
                "action": action_record,
                "reward": float(reward),
                "cumulative_reward": float(cumulative_reward),
                "distance": float(distance)
            })

            if terminated or truncated:
                break

        # Determine episode ending
        if terminated and max_distance >= 100:
            ending = "success_proxy"
        elif truncated:
            ending = "truncated"
        elif terminated:
            ending = "terminated_fall_or_failure"
        else:
            ending = "max_steps_reached"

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
            f"Max distance: {max_distance:.2f} m | "
            f"Steps: {episode_length} | "
            f"Ending: {ending}"
        )

    return (pd.DataFrame(episode_results), pd.DataFrame(step_results))

def run_experiments(new_agent, n_runs, base_seed, output_dir, n_episodes, browser_path, driver_path, max_steps):
    # Execute independent experiments using different seeds
    all_episodes = []
    all_steps = []

    for run_id in range(1, n_runs + 1):
        run_seed = base_seed + (run_id - 1) * 1000

        print("\n" + "=" * 60)
        print(f"STARTING RUN {run_id}/{n_runs} | SEED: {run_seed}")
        print("=" * 60)

        # A fresh environment is created for every independent run.
        env = create_environment(browser_path, driver_path, max_steps)
        try:
            agent = new_agent(env, run_seed) # initialize a new agent for this run
            episodes, steps = run_agent(agent=agent, env=env, run_id=run_id, run_seed=run_seed, n_episodes=n_episodes, max_steps=max_steps)
        finally:
            env.close()
        all_episodes.append(episodes)
        all_steps.append(steps)

        # Save each run immediately
        run_dir = output_dir / f"run_{run_id:02d}"
        run_dir.mkdir(parents=True, exist_ok=True)
        episodes.to_csv(run_dir / "episodes.csv", index=False)
        steps.to_csv(run_dir / "steps.csv", index=False)

    episodes = pd.concat(all_episodes, ignore_index=True)
    steps = pd.concat(all_steps, ignore_index=True)
    return episodes, steps

def save_results(episodes, steps, output_dir, n_episodes, base_seed, agent_name):
    episodes.to_csv(output_dir / "episodes.csv", index=False)
    steps.to_csv(output_dir / "steps.csv", index=False)
    metrics = ["total_reward", "max_distance_proxy_m", "episode_length"]

    run_summary = episodes.groupby("run")[metrics].agg(["mean", "std"])
    run_summary.columns = [
        f"{metric}_{stat}" for metric, stat in run_summary.columns
    ]
    run_summary = run_summary.reset_index()
    run_summary.to_csv(output_dir / "run_summary.csv", index=False)

    # Overall statistics are calculated across all episodes.
    overall_summary = {
        "agent": agent_name,
        "number_of_independent_runs": int(episodes["run"].nunique()),
        "episodes_per_run": n_episodes,
        "total_number_of_episodes": len(episodes),
        "base_seed": base_seed,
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

    with open(output_dir / "summary.json", "w") as file:
        json.dump(overall_summary, file, indent=4)

    print("\nOVERALL SUMMARY")
    for metric, value in overall_summary.items():
        print(f"{metric}: {value}")

    print("\nRUN-LEVEL SUMMARY")
    print(run_summary.to_string(index=False))

def plot_results(episodes, steps, plots_dir, n_runs, agent_name):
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
    plt.title(f"{agent_name} Agent - Mean Episode Reward Across Independent Runs")
    plt.grid()
    plt.legend()
    plt.savefig(plots_dir / "mean_episode_rewards.png")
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
    plt.title(f"{agent_name} Agent - Mean Maximum Distance Across Runs")
    plt.grid()
    plt.legend()
    plt.savefig(plots_dir / "mean_episode_distances.png")
    plt.close()

    # 3. Distribution of mean reward across independent runs.
    run_mean_rewards = episodes.groupby("run")["total_reward"].mean()
    plt.figure(figsize=(10, 5))
    plt.bar(run_mean_rewards.index, run_mean_rewards.values)
    plt.xlabel("Independent run")
    plt.ylabel("Mean episode reward")
    plt.title(f"{agent_name} Agent - Mean Reward per Independent Run")
    plt.xticks(range(1, n_runs + 1))
    plt.grid(axis="y")
    plt.savefig(plots_dir / "run_mean_rewards.png")
    plt.close()

    # 4. Distribution of mean maximum distance across runs.
    run_mean_distances = episodes.groupby("run")["max_distance_proxy_m"].mean()
    plt.figure(figsize=(10, 5))
    plt.bar(run_mean_distances.index, run_mean_distances.values)
    plt.xlabel("Independent run")
    plt.ylabel("Mean maximum distance (m)")
    plt.title(f"{agent_name} Agent - Mean Distance per Independent Run")
    plt.xticks(range(1, n_runs + 1))
    plt.grid(axis="y")
    plt.savefig(plots_dir / "run_mean_distances.png")
    plt.close()

    # 5. Episode length distribution across runs.
    plt.figure(figsize=(10, 5))
    for run_id, run_data in episodes.groupby("run"):
        plt.plot(run_data["episode"], run_data["episode_length"], alpha=0.6, label=f"Run {run_id}")
    plt.xlabel("Episode")
    plt.ylabel("Number of steps")
    plt.title(f"{agent_name} Agent - Episode Length Across Runs")
    plt.grid()
    plt.legend()
    plt.savefig(plots_dir / "episode_lengths_by_run.png")
    plt.close()

    # 6. Average reward at each timestep across all runs and episodes.
    mean_step_reward = steps.groupby("step")["reward"].mean()
    plt.figure(figsize=(10, 5))
    plt.plot(mean_step_reward.index, mean_step_reward.values)
    plt.xlabel("Step")
    plt.ylabel("Mean reward")
    plt.title(f"{agent_name} Agent - Average Reward per Timestep")
    plt.grid()
    plt.savefig(plots_dir / "mean_step_reward.png")
    plt.close()
def plot_training_curves(output_dir, plots_dir, window=100):
    # Learning curves from the Monitor logs written during training
    metrics = {"r": "Episode reward", "distance": "Final distance", "l": "Episode length"}
    logs = sorted(output_dir.glob("seed_*/train.monitor.csv"))
    for column, label in metrics.items():
        plt.figure(figsize=(10, 5))
        for log in logs:
            data = pd.read_csv(log, skiprows=1)
            smooth = data[column].rolling(window, min_periods=1).mean()
            plt.plot(data["l"].cumsum(), smooth, label=log.parent.name)
        plt.xlabel("Training steps")
        plt.ylabel(label)
        plt.title(f"Training - {label} ({window}-episode moving average)")
        plt.grid()
        plt.legend()
        plt.savefig(plots_dir / f"training_{column}.png")
        plt.close()

# DQN related
def plot_diagnostics(output_dir, plots_dir):
    # DQN internals from diagnostics.csv, one line per seed
    logs = {p.parent.name: pd.read_csv(p) for p in sorted(output_dir.glob("seed_*/diagnostics.csv"))}
    if not logs:
        return
    figures = {
        "td_loss": ["td_loss"],
        "q_values": ["q_mean", "q_max"],
        "online_vs_target_q": ["online_q_taken", "target_q"],
        "td_error": ["td_error_abs"],
        "grad_norm": ["grad_norm_mean", "grad_norm_max"],
        "epsilon": ["epsilon"],
    }
    for name, columns in figures.items():
        plt.figure(figsize=(10, 5))
        for seed, data in logs.items():
            for column, style in zip(columns, ["-", "--"]):
                plt.plot(data["step"], data[column], style, label=f"{seed} {column}")
        plt.xlabel("Training steps")
        plt.ylabel(name)
        plt.title(f"DQN diagnostics - {name}")
        plt.grid()
        plt.legend()
        plt.savefig(plots_dir / f"diag_{name}.png")
        plt.close()

    # Action distribution over training, one figure per seed
    for seed, data in logs.items():
        actions = [c for c in data.columns if c.startswith("action_")]
        plt.figure(figsize=(10, 5))
        plt.stackplot(data["step"], data[actions].T.values, labels=actions)
        plt.xlabel("Training steps")
        plt.ylabel("Fraction of actions")
        plt.title(f"DQN action distribution - {seed}")
        plt.legend(loc="center left", bbox_to_anchor=(1, 0.5))
        plt.savefig(plots_dir / f"diag_actions_{seed}.png", bbox_inches="tight")
        plt.close()