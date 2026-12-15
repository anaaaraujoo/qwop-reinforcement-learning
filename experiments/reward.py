import json
from pathlib import Path

import gymnasium as gym
import numpy as np

# qwop-gym observation: 12 body parts x 5 floats, torso first: [pos_x, pos_y, angle, vel_x, vel_y].
# The env normalizes them: pos_y = y / 10 (decimeters), angle = angle / 6 (radians).
TORSO_Y, TORSO_ANGLE = 1, 2
ANGLE_SCALE = 6.0


def wrap_angle(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def torso_features(obs):
    # (normalized height, angle in radians)
    return float(obs[TORSO_Y]), float(obs[TORSO_ANGLE]) * ANGLE_SCALE


def validate_calibration(c):
    # Returns a list of problems (empty = the calibration looks usable)
    problems = []
    if c["n_fall"] < 5:
        problems.append(f"only {c['n_fall']} failed episodes were observed - increase n_episodes")
    if abs(c["y_ref"] - c["y_fall"]) < 3 * max(c["y_fall_spread"], 1e-3):
        problems.append("standing and fallen torso heights overlap - the height term is unreliable "
                        "(check TORSO_Y and that the torso is the first body part)")
    if abs(wrap_angle(c["a_fall"] - c["a_ref"])) < 0.2:
        problems.append("standing and fallen torso angles are almost equal - the angle term does not "
                        "discriminate (check TORSO_ANGLE, or use w_angle=0)")
    return problems


def calibrate(env, n_episodes=20, max_steps=300, seed=0, path=None):
    # Play random actions to measure what "standing" and "fallen" look like for the torso, so the
    # potential does not depend on assumptions about axis direction or angle convention.
    start, fall = [], []
    for episode in range(n_episodes):
        # a seeded reset reloads the page (slow), so only the first reset is seeded
        obs, info = env.reset(seed=seed) if episode == 0 else env.reset()
        start.append(torso_features(obs))
        for _ in range(max_steps):
            obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
            if terminated or truncated:
                if terminated and not info.get("is_success", False):
                    fall.append(torso_features(obs))
                break
    if not fall:
        raise RuntimeError("No failed episode observed - increase n_episodes or max_steps")
    start, fall = np.array(start), np.array(fall)
    calibration = {
        "y_ref": float(np.median(start[:, 0])), "a_ref": float(np.median(start[:, 1])),
        "y_fall": float(np.median(fall[:, 0])), "a_fall": float(np.median(fall[:, 1])),
        "n_start": len(start), "n_fall": len(fall),
        "y_fall_spread": float(fall[:, 0].std()), "a_fall_spread": float(fall[:, 1].std()),
    }
    for problem in validate_calibration(calibration):
        print("CALIBRATION WARNING:", problem)
    if path is not None:
        Path(path).write_text(json.dumps(calibration, indent=4))
    return calibration


class QWOPRewardWrapper(gym.Wrapper):
    # Potential-based shaping on top of the qwop-gym reward:
    #   reward = base_reward + scale * (gamma * phi(s') - phi(s)),  phi = 0 on termination.
    # phi is 1 for the standing pose and falls to 0 as the torso drops and tilts away from it.
    # With gamma equal to the agent's gamma, this does not change the optimal policy; it only gives
    # a denser learning signal, so expect it to affect how FAST the agent learns, not where it ends up.
    # Use it for TRAINING only and evaluate on the unwrapped env, so the evaluation reward stays
    # comparable with the baselines.

    def __init__(self, env, calibration, gamma=0.99, scale=1.0, w_height=0.5, w_angle=0.5):
        super().__init__(env)
        self.gamma = gamma
        self.scale = scale
        self.w_height = w_height
        self.w_angle = w_angle
        self.y_ref, self.y_fall = calibration["y_ref"], calibration["y_fall"]
        self.a_ref, self.a_fall = calibration["a_ref"], calibration["a_fall"]
        self.height_range = self.y_ref - self.y_fall
        self.angle_range = max(abs(wrap_angle(self.a_fall - self.a_ref)), 0.1)
        if abs(self.height_range) < 1e-6:
            raise ValueError("Calibration: standing and fallen torso heights are identical")
        self.previous_potential = 0.0

    def potential(self, obs):
        y, angle = torso_features(obs)
        height_score = np.clip((y - self.y_fall) / self.height_range, 0.0, 1.0)
        deviation = abs(wrap_angle(angle - self.a_ref))
        upright_score = np.clip(1.0 - deviation / self.angle_range, 0.0, 1.0)
        return float(self.w_height * height_score + self.w_angle * upright_score)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.previous_potential = self.potential(obs)
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        # a terminal state has potential 0; a time-limit truncation keeps its potential
        potential = 0.0 if terminated else self.potential(obs)
        shaping = self.scale * (self.gamma * potential - self.previous_potential)
        self.previous_potential = potential

        info = dict(info)
        info["base_reward"] = float(reward)
        info["shaping_reward"] = float(shaping)
        return obs, float(reward) + shaping, terminated, truncated, info


def check_potential(env, calibration, n_episodes=3, max_steps=300):
    # Sanity check on the REAL game: the potential should be about 1 at the start and clearly lower
    # in the state where the athlete has just fallen.
    wrapped = QWOPRewardWrapper(env, calibration)
    starts, ends = [], []
    for _ in range(n_episodes):
        obs, info = wrapped.reset()
        starts.append(wrapped.previous_potential)
        for _ in range(max_steps):
            obs, reward, terminated, truncated, info = wrapped.step(wrapped.action_space.sample())
            if terminated or truncated:
                break
        ends.append(wrapped.potential(obs))     # potential of the last observation (fallen state)
    result = {"start_potential": float(np.mean(starts)), "end_potential": float(np.mean(ends))}
    result["ok"] = result["start_potential"] - result["end_potential"] > 0.3
    print(f"Potential check: start {result['start_potential']:.2f} -> end {result['end_potential']:.2f}",
          "(OK)" if result["ok"] else "(WARNING: the potential does not separate standing from fallen)")
    return result