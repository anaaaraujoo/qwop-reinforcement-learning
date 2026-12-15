import csv
import json
from pathlib import Path

import gymnasium as gym
import numpy as np

H_MOD = 9
NOMINAL = {"torque": 1.0, "mass": 1.0, "gravity": 1.0}
RANGES = {"torque": (0.8, 1.2), "mass": (0.9, 1.1), "gravity": (0.7, 1.3)}
# used to scale each parameter to roughly -1..1 in the observation
SPREAD = {"torque": 0.2, "mass": 0.1, "gravity": 0.3}
SIDES = {-1: ["leftKnee"], 1: ["rightKnee"], 0: ["leftKnee", "rightKnee"]}


class QWOPCustomWrapper(gym.Wrapper):
    def __init__(
        self,
        env,
        eval_mode=False,
        fixed_params=None,
        p_cramp=0.3,
        cramp_steps=(50, 300),
        cramp_factor=0.5,
        cramp_side=None,  # -1 left, 1 right, 0 both, None = random
        observe_params=True,  # torque, mass, gravity
        observe_cramp=True,  # cramp_active, cramp_side
        gravity_shift_step=None,  # evaluation stress test only
        gravity_shift=1.4,
        torso_y_limit=None,  # y points DOWN; measure before enabling
        torso_penalty=0.1,
        log_path=None,
    ):
        super().__init__(env)
        self.eval_mode = eval_mode
        self.fixed_params = {**NOMINAL, **(fixed_params or {})}
        self.p_cramp = p_cramp
        self.cramp_steps = cramp_steps
        self.cramp_factor = cramp_factor
        self.fixed_side = cramp_side
        self.observe_params = observe_params
        self.observe_cramp = observe_cramp
        self.gravity_shift_step = gravity_shift_step
        self.gravity_shift = gravity_shift
        self.torso_y_limit = torso_y_limit
        self.torso_penalty = torso_penalty
        self.log_path = Path(log_path) if log_path else None
        self.episode = 0

        n_extra = 3 * observe_params + 2 * observe_cramp
        if n_extra:
            extra = np.full(n_extra, 5, dtype=np.float32)
            space = env.observation_space
            self.observation_space = gym.spaces.Box(
                low=np.concatenate([space.low, -extra]),
                high=np.concatenate([space.high, extra]),
                dtype=np.float32,
            )

    def send_mod(self, **msg):
        data = bytes([H_MOD]) + json.dumps(msg).encode()
        reply = self.env.unwrapped.client.send(data)
        if reply[0] != H_MOD:
            raise RuntimeError("Mods not active. Did you run install_mods.py?")
        return json.loads(reply[1:])

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            # seeding reloads the page, which wipes our changes, so do it first
            self.env.reset(seed=seed)
            self.np_random = np.random.default_rng(seed)

        rng = self.np_random
        if self.eval_mode:
            self.params = dict(self.fixed_params)
        else:
            self.params = {k: float(rng.uniform(*v)) for k, v in RANGES.items()}

        self.cramp_at = None
        self.cramp_side = 0
        if rng.random() < self.p_cramp:
            self.cramp_at = int(rng.integers(*self.cramp_steps, endpoint=True))
            side = self.fixed_side
            self.cramp_side = int(rng.choice([-1, 0, 1])) if side is None else side
        self.episode_cramp_factor = self.cramp_factor
        self.cramp_active = False
        self.t = 0
        self.total_reward = 0.0

        # what the agent is shown; later changes (gravity shift) stay hidden
        self.observed = dict(self.params)
        self.send_mod(**self.params)  # torque and mass are read during reset
        obs, info = self.env.reset(options=options)
        # the game's reset restores gravity, so apply it again afterwards
        self.send_mod(gravity=self.params["gravity"])
        return self._augment(obs), self._info(info)

    def step(self, action):
        # apply events before stepping, so the returned obs reflects them
        if self.t == self.cramp_at:
            factor = self.episode_cramp_factor
            self.send_mod(cramp={j: factor for j in SIDES[self.cramp_side]})
            self.cramp_active = True
        if self.t == self.gravity_shift_step:
            self.params["gravity"] *= self.gravity_shift
            self.send_mod(gravity=self.params["gravity"])

        obs, reward, terminated, truncated, info = self.env.step(action)
        self.t += 1

        if self.torso_y_limit is not None:
            torso_y = self.env.unwrapped.pos_y.denormalize(obs[1])
            reward -= self.torso_penalty * max(0.0, torso_y - self.torso_y_limit)

        reward = float(reward)
        self.total_reward += reward
        info = self._info(info)
        if terminated or truncated:
            self._log(info, terminated)
        return self._augment(obs), reward, terminated, truncated, info

    def set_cramp_factor(self, factor):
        """For curriculum training. Applies from the next episode."""
        self.cramp_factor = factor

    def _augment(self, obs):
        extra = []
        if self.observe_params:
            extra += [(self.observed[k] - 1) / SPREAD[k] for k in NOMINAL]
        if self.observe_cramp:
            extra += [self.cramp_active, self.cramp_side if self.cramp_active else 0]
        if not extra:
            return obs
        return np.concatenate([obs, np.array(extra, dtype=np.float32)])

    def _info(self, info):
        return {
            **info,
            **self.params,
            "cramp_at": self.cramp_at,
            "cramp_active": self.cramp_active,
            "cramp_side": self.cramp_side,
        }

    def _log(self, info, terminated):
        self.episode += 1
        if not self.log_path:
            return
        row = {
            "episode": self.episode,
            **self.params,
            "cramp_at": self.cramp_at,
            "cramp_happened": self.cramp_active,
            "cramp_side": self.cramp_side,
            "cramp_factor": self.episode_cramp_factor,
            "steps": self.t,
            "game_time": float(info["time"]),
            "distance": float(info["distance"]),
            "total_reward": self.total_reward,
            "fell": bool(terminated and not info["is_success"]),
            "success": bool(info["is_success"]),
        }
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        new = not self.log_path.exists()
        with self.log_path.open("a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=row)
            if new:
                writer.writeheader()
            writer.writerow(row)
