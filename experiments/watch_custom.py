"""Watch a saved model play in the visible game (the stats table and cramp banner
show on the page).

    uv run python -m experiments.watch_custom models/custom/randomised-hidden_cramp/ppo_seed_10.zip
    uv run python -m experiments.watch_custom MODEL.zip --scenario cramp_both --episodes 3

Part 1 models (models/ppo, models/dqn) work too; see experiments/eval_custom.py
for how their settings are guessed. The policy is deterministic, as in the evaluation.
"""
import argparse
import os
import time

import gymnasium as gym
import numpy as np
import qwop_gym  # noqa: F401  (registers QWOP-v1)

from experiments.custom_common import ALGORITHMS, MAX_STEPS, wrap_env
from experiments.eval_custom import SCENARIOS, read_meta

SECONDS_PER_STEP = 4 / 30  # 4 game frames at 30 fps: real time


def make_watch_env():
    return gym.make(
        "QWOP-v1",
        browser=os.environ["BROWSER_PATH"],
        driver=os.environ["DRIVER_PATH"],
        render_mode="browser",
        game_in_browser=True,
        auto_draw=True,
        stat_in_browser=True,
        frames_per_step=4,
        reduced_action_set=True,
        max_episode_steps=MAX_STEPS,
    )


def watch(model_path, scenario, episodes, pause, make_env=make_watch_env, seed=12345):
    meta = read_meta(model_path, {})
    model = ALGORITHMS[meta["algo"]]["cls"].load(model_path, device="cpu")
    venv = wrap_env(make_env(), meta["observation"], meta["n_stack"], **SCENARIOS[scenario])
    try:
        venv.seed(seed)
        obs = venv.reset()
        state, starts = None, np.ones((1,), dtype=bool)
        for episode in range(1, episodes + 1):
            done = False
            while not done:
                action, state = model.predict(obs, state=state, episode_start=starts,
                                              deterministic=True)
                obs, _, dones, infos = venv.step(action)
                starts, done, info = dones, bool(dones[0]), infos[0]
                time.sleep(pause)
            print(f"Episode {episode}: {info['distance']:.1f} m in {info['time']:.1f} s "
                  f"(cramp: {'yes' if info['cramp_active'] else 'no'})")
    finally:
        venv.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model")
    parser.add_argument("--scenario", choices=SCENARIOS, default="nominal")
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--fast", action="store_true", help="do not slow down to real time")
    args = parser.parse_args()
    from dotenv import load_dotenv
    load_dotenv()
    watch(args.model, args.scenario, args.episodes, 0 if args.fast else SECONDS_PER_STEP)


if __name__ == "__main__":
    main()
