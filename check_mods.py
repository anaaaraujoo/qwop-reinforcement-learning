"""Run once to confirm the parameters really change inside the game."""
import os
import time
import gymnasium as gym
import numpy as np
import qwop_gym  # registers QWOP-v1
from dotenv import load_dotenv

from qwop_wrapper import QWOPCustomWrapper

load_dotenv()

env = gym.make(
    "QWOP-v1",
    browser=os.environ["BROWSER_PATH"],
    driver=os.environ["DRIVER_PATH"],
    frames_per_step=4,
    reduced_action_set=True,
    render_mode="browser",
    auto_draw=True,
    stat_in_browser=True,
)
env = QWOPCustomWrapper(env, eval_mode=True, p_cramp=0)


def show(label):
    print(label, env.send_mod())


def run(gravity=1.0, mass=1.0, cramp=None):
    """Hold one action for a few steps and return the final game state."""
    env.fixed_params = {"torque": 1.0, "mass": mass, "gravity": gravity}
    env.reset()
    rng = np.random.default_rng(0)  # same action sequence in every run
    if cramp:
        env.send_mod(cramp={"leftKnee": cramp, "rightKnee": cramp})
    for _ in range(500):
        obs, _, terminated, truncated, _ = env.step(int(rng.integers(env.action_space.n)))
        env.render()
        time.sleep(0.1)
        if terminated or truncated:  # stepping a finished game divides by zero
            break
    return obs[:60]


try:
    env.reset()
    show("nominal:")
    env.fixed_params = {"torque": 0.5, "mass": 1.5, "gravity": 0.7}
    env.reset()
    show("changed:")
    env.step(0)
    show("changed, after a step:")
    normal = run()
    low_gravity = run(gravity=0.7)
    heavy = run(mass=1.5)
    cramped = run(cramp=0.05)
    print("max obs difference with low gravity:", abs(normal - low_gravity).max())
    print("max obs difference with 1.5x mass:", abs(normal - heavy).max())
    print("max obs difference with cramped knees:", abs(normal - cramped).max())
    print("max obs difference between two normal runs:", abs(normal - run()).max())
finally:
    env.close()
