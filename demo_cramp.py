"""Watch a forced cramp. Uses ppo_baseline.zip if present, else presses no keys."""
import os
import time
from pathlib import Path

import gymnasium as gym
import qwop_gym  # registers QWOP-v1
from dotenv import load_dotenv
from stable_baselines3 import PPO

from qwop_wrapper import QWOPCustomWrapper

load_dotenv()

env = gym.make(
    "QWOP-v1",
    browser=os.environ["BROWSER_PATH"],
    driver=os.environ["DRIVER_PATH"],
    frames_per_step=4,
    reduced_action_set=True,
    render_mode="browser",
    stat_in_browser=True,
    max_episode_steps=300,
)
env = QWOPCustomWrapper(
    env,
    eval_mode=True,
    p_cramp=1,
    cramp_steps=(20, 20),
    cramp_side=-1,
    cramp_factor=0.1,  # exaggerated so it is easy to see
)

path = Path("ppo_baseline.zip")
model = PPO.load(path, device="cpu") if path.exists() else None

try:
    obs, info = env.reset()
    env.render()
    done = False
    while not done:
        action = int(model.predict(obs, deterministic=True)[0]) if model else 0
        obs, reward, terminated, truncated, info = env.step(action)
        env.render()
        time.sleep(0.15)
        done = terminated or truncated
    time.sleep(3)
finally:
    env.close()
