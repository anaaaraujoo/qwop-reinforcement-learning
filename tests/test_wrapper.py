"""Tests for QWOPCustomWrapper. They use qwop-gym's mock client, so no
browser or chromedriver is needed."""
import csv
import json

import gymnasium as gym
import pytest
import qwop_gym  # noqa: F401  (registers QWOP-v1)

from qwop_custom import QWOPCustomWrapper

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")

MOD, RELOAD, ACK = 9, 8, 1


@pytest.fixture
def make():
    """Returns (build_env, sent) where sent records every mod message."""
    sent = []

    def build(**kwargs):
        base = gym.make("QWOP-v1", browser_mock=True).unwrapped
        real_send = base.client.send

        def send(data):
            if data[0] == MOD:
                sent.append(json.loads(data[1:]))
                return bytes([MOD]) + b"{}"
            if data[0] == RELOAD:
                return bytes([ACK])
            return real_send(data)

        base.client.send = send
        return QWOPCustomWrapper(gym.wrappers.TimeLimit(base, 20), **kwargs)

    return build, sent


def run_episode(env):
    obs, info = env.reset(seed=1)
    done = False
    while not done:
        obs, reward, terminated, truncated, info = env.step(0)
        done = terminated or truncated
    return info


@pytest.mark.parametrize(
    "kwargs,size",
    [
        ({}, 65),
        ({"observe_cramp": False}, 63),
        ({"observe_params": False}, 62),
        ({"observe_params": False, "observe_cramp": False}, 60),
    ],
)
def test_observation_size(make, kwargs, size):
    build, _ = make
    env = build(**kwargs)
    obs, _ = env.reset(seed=0)
    assert obs.shape == (size,) and env.observation_space.contains(obs)
    obs, *_ = env.step(0)
    assert obs.shape == (size,) and env.observation_space.contains(obs)


def test_cramp_fires_at_the_chosen_step(make):
    build, sent = make
    env = build(p_cramp=1, cramp_steps=(3, 3), cramp_side=-1, cramp_factor=0.4)
    env.reset(seed=0)
    for _ in range(3):
        _, _, _, _, info = env.step(0)
    assert not info["cramp_active"]
    _, _, _, _, info = env.step(0)
    assert info["cramp_active"] and info["cramp_side"] == -1
    assert {"cramp": {"leftKnee": 0.4}} in sent


def test_eval_mode_is_fixed_and_cramp_free(make):
    build, sent = make
    env = build(eval_mode=True, p_cramp=0, fixed_params={"gravity": 1.2})
    info = run_episode(env)
    assert (info["torque"], info["mass"], info["gravity"]) == (1.0, 1.0, 1.2)
    assert not any("cramp" in message for message in sent)


def test_gravity_is_applied_again_after_reset(make):
    build, sent = make
    env = build()
    env.reset(seed=0)
    assert set(sent[0]) == {"torque", "mass", "gravity"}
    assert set(sent[1]) == {"gravity"}


def test_same_seed_gives_same_parameters(make):
    build, _ = make
    first = build().reset(seed=5)[1]
    second = build().reset(seed=5)[1]
    for key in ("torque", "mass", "gravity", "cramp_at", "cramp_side"):
        assert first[key] == second[key]


def test_parameters_stay_in_range(make):
    build, _ = make
    env = build()
    for seed in range(30):
        info = env.reset(seed=seed)[1]
        assert 0.8 <= info["torque"] <= 1.2
        assert 0.9 <= info["mass"] <= 1.1
        assert 0.7 <= info["gravity"] <= 1.3


def test_episode_is_logged(make, tmp_path):
    build, _ = make
    log = tmp_path / "logs" / "run.csv"
    env = build(log_path=log, p_cramp=1, cramp_steps=(3, 3))
    run_episode(env)
    run_episode(env)
    rows = list(csv.DictReader(log.open()))
    assert [r["episode"] for r in rows] == ["1", "2"]
    assert rows[0]["cramp_happened"] == "True"
    assert {"torque", "mass", "gravity", "distance", "fell"} <= set(rows[0])
