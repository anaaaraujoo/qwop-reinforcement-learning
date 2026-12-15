"""Shared setup for the custom-environment experiments (training and evaluation).

The agent never sees the cramp. By default it does see the episode's torque,
mass and gravity (see OBSERVATIONS for the alternatives and why).
"""
import os

import gymnasium as gym
import qwop_gym  # noqa: F401  (registers QWOP-v1)
from dotenv import load_dotenv
from sb3_contrib import QRDQN, RecurrentPPO
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack

from qwop_custom import QWOPCustomWrapper

load_dotenv()

MAX_STEPS = 1000  # per episode, same as experiments/dqn.py


class LinearSchedule:
    """Learning rate that falls linearly from `start` to 0 over training.

    A class (not a lambda) so that saved models can be loaded again anywhere.
    SB3 calls it with the fraction of training that is left, from 1 to 0.
    """

    def __init__(self, start):
        self.start = float(start)

    def __call__(self, progress_remaining):
        return progress_remaining * self.start

    def __repr__(self):
        return f"linear:{self.start:g}"

# What the agent sees besides the 60 body values.
#
# hidden_cramp (main): torque, mass and gravity are public, the cramp is not.
#   They stay constant during an episode, so they are context the agent can
#   use. They also give a baseline: with the expected leg response known, a
#   cramp shows up as a deviation, so memory only has to solve one inference
#   problem (the cramp) and not two.
# hidden_all: nothing extra (60 values, same as the original environment).
#   Harder, and the only setting in which models trained on the original
#   environment can be evaluated.
# visible_cramp: everything public. A reference: a plain MLP can just react to
#   the flag.
OBSERVATIONS = {
    "hidden_cramp": dict(observe_params=True, observe_cramp=False),
    "hidden_all": dict(observe_params=False, observe_cramp=False),
    "visible_cramp": dict(observe_params=True, observe_cramp=True),
}

# What the environment does during TRAINING.
TRAIN_ENVS = {
    "randomised": {},  # random torque/mass/gravity, cramp in 30% of episodes
    "vanilla": dict(eval_mode=True, p_cramp=0),  # nominal body, never a cramp
    # random torque/mass/gravity as in "randomised", but never a cramp: an ablation
    # that shows whether the cramp, or the body randomisation, shapes the gait
    "no_cramp": dict(p_cramp=0),
}

# Hyperparameters are starting points, not tuned values. The DQN-style values
# match agents/dqn_agent.py so that the comparison with it is fair.
_MLP = dict(net_arch=[256, 256])
ALGORITHMS = {
    "ppo": dict(
        cls=PPO, policy="MlpPolicy", n_stack=1,
        kwargs=dict(n_steps=2048, batch_size=64, n_epochs=10, learning_rate=3e-4,
                    gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.01,
                    policy_kwargs=_MLP),
    ),
    # same PPO, but it sees the last 4 observations (cheap memory)
    "ppo_stack": dict(
        cls=PPO, policy="MlpPolicy", n_stack=4,
        kwargs=dict(n_steps=2048, batch_size=64, n_epochs=10, learning_rate=3e-4,
                    gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.01,
                    policy_kwargs=_MLP),
    ),
    # PPO with an LSTM (learned memory)
    "recurrent_ppo": dict(
        cls=RecurrentPPO, policy="MlpLstmPolicy", n_stack=1,
        kwargs=dict(n_steps=512, batch_size=128, n_epochs=10, learning_rate=3e-4,
                    gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.01,
                    policy_kwargs=dict(lstm_hidden_size=128, net_arch=[128, 128])),
    ),
    # plain DQN with the settings of agents/dqn_agent.py (part 1 of the project)
    "dqn": dict(
        cls=DQN, policy="MlpPolicy", n_stack=1,
        kwargs=dict(learning_rate=1e-4, buffer_size=100_000, learning_starts=10_000,
                    batch_size=64, gamma=0.99, train_freq=4, gradient_steps=1,
                    exploration_fraction=0.3, exploration_initial_eps=1.0,
                    exploration_final_eps=0.05, target_update_interval=2_000,
                    policy_kwargs=_MLP),
    ),
    # off-policy, distributional Q-learning
    "qrdqn": dict(
        cls=QRDQN, policy="MlpPolicy", n_stack=1,
        kwargs=dict(learning_rate=1e-4, buffer_size=100_000, learning_starts=10_000,
                    batch_size=64, gamma=0.99, train_freq=4, gradient_steps=1,
                    exploration_fraction=0.3, exploration_initial_eps=1.0,
                    exploration_final_eps=0.05, target_update_interval=2_000,
                    policy_kwargs=_MLP),
    ),
}


def make_base_env():
    """The unmodified qwop-gym environment, with the project's settings."""
    return gym.make(
        "QWOP-v1",
        browser=os.environ["BROWSER_PATH"],
        driver=os.environ["DRIVER_PATH"],
        render_mode=None,
        game_in_browser=False,
        frames_per_step=4,       # one decision every 4 game frames
        reduced_action_set=True,  # 9 actions
        max_episode_steps=MAX_STEPS,
    )


def wrap_env(base, observation, n_stack=1, monitor_path=None, **wrapper_kwargs):
    """Wrap an existing base environment. Returns a VecEnv.

    Closing the returned VecEnv closes `base` as well.
    """
    kwargs = {**OBSERVATIONS[observation], **wrapper_kwargs}

    def factory():
        env = QWOPCustomWrapper(base, **kwargs)
        # Monitor goes outside the wrapper so it records the wrapper's reward
        return Monitor(env, monitor_path, info_keywords=("distance",))

    venv = DummyVecEnv([factory])
    return VecFrameStack(venv, n_stack) if n_stack > 1 else venv


def make_vec_env(observation, n_stack=1, monitor_path=None, base_factory=None,
                 **wrapper_kwargs):
    """Builds a fresh game, wrapped for the given observation setting."""
    base = (base_factory or make_base_env)()
    return wrap_env(base, observation, n_stack, monitor_path, **wrapper_kwargs)
