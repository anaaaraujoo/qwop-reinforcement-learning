import os

import gymnasium as gym
import qwop_gym  # registers QWOP-v1
from dotenv import load_dotenv
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

from qwop_custom import QWOPCustomWrapper

load_dotenv()

env = gym.make(
    "QWOP-v1",
    browser=os.environ["BROWSER_PATH"],
    driver=os.environ["DRIVER_PATH"],
    frames_per_step=4,
    reduced_action_set=True,
    max_episode_steps=1000,
)
env = Monitor(QWOPCustomWrapper(env, log_path="logs/train.csv"))

model = PPO("MlpPolicy", env, device="cpu", verbose=1, tensorboard_log="data/")
try:
    model.learn(1_000_000)
finally:
    model.save("ppo_random")
    env.close()
