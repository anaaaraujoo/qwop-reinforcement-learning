"""Shared fixtures: a QWOP environment backed by qwop-gym's mock client, so the
tests need no browser or chromedriver."""
import json

import gymnasium as gym
import numpy as np
import pytest
import qwop_gym  # noqa: F401  (registers QWOP-v1)

MOD, RELOAD, ACK = 9, 8, 1


def _no_nan(reward):
    # the mock game never advances time, which makes qwop-gym's speed NaN
    return 0.0 if np.isnan(reward) else reward


@pytest.fixture
def mock_base():
    """Returns (factory, sent). factory() builds a mock game that ends after
    20 steps; sent records every message our JavaScript would receive."""
    sent = []

    def factory():
        base = gym.make("QWOP-v1", browser_mock=True).unwrapped
        base.proc = None  # the mock game has no browser process to close
        real_send = base.client.send

        def send(data):
            if data[0] == MOD:
                sent.append(json.loads(data[1:]))
                return bytes([MOD]) + b"{}"
            if data[0] == RELOAD:
                return bytes([ACK])
            return real_send(data)

        base.client.send = send
        return gym.wrappers.TransformReward(gym.wrappers.TimeLimit(base, 20), _no_nan)

    return factory, sent
