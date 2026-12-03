import time
import gymnasium as gym
import qwop_gym

env = gym.make(
    "QWOP-v1",
    browser="/usr/bin/google-chrome",
    driver="/home/jorge/.local/share/chromedriver-linux64/chromedriver",
    render_mode="browser",
    auto_draw=True,
    stat_in_browser=True,
    frames_per_step=4,
    reduced_action_set=True,
)

obs, info = env.reset(seed=0)
env.render()

for _ in range(500):
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
    env.render()
    if terminated or truncated:
        time.sleep(1)
        obs, info = env.reset()
        env.render()

env.close()
