import time
import gymnasium as gym
import qwop_gym
from stable_baselines3 import DQN
from experiments.dqn import BROWSER_PATH, DRIVER_PATH, MODELS_DIR, MAX_STEPS
from pathlib import Path

BROWSER_PATH = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
DRIVER_PATH = Path(r"C:\Users\franc\.cache\selenium\chromedriver\win64\158.0.8127.91\chromedriver.exe")
MODELS_DIR = Path("models/dqn")

def main():
    model = DQN.load(MODELS_DIR / "dqn_seed_10")

    env = gym.make(
        "QWOP-v1",
        browser=str(BROWSER_PATH),
        driver=str(DRIVER_PATH),
        render_mode="browser",
        game_in_browser=True,
        auto_draw=True,
        stat_in_browser=True,
        frames_per_step=4,
        reduced_action_set=True,
        max_episode_steps=MAX_STEPS,
    )

    try:
        for episode in range(3):
            obs, info = env.reset()
            done = False
            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(int(action))
                done = terminated or truncated
                time.sleep(4 / 30)
            print(f"Episode {episode + 1}: {info['distance']:.1f} m in {info['time']:.1f} s")
            time.sleep(2)
    finally:
        env.close()

if __name__ == "__main__":
    main()