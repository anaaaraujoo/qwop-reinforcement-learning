import os
import gymnasium as gym
import qwop_gym  # registers QWOP-v1
from dotenv import load_dotenv

load_dotenv()

env = gym.make(
    "QWOP-v1",
    browser=os.environ["BROWSER_PATH"],
    driver=os.environ["DRIVER_PATH"],
    frames_per_step=4,
    reduced_action_set=True,
)

obs, info = env.reset(seed=0)
total = 0.0
for _ in range(500):
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
    total += reward
    if terminated or truncated:
        print("episode reward:", total)
        obs, info = env.reset()
        total = 0.0
env.close()
