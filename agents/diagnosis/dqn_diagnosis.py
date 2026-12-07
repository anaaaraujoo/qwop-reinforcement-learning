import csv
import numpy as np
import torch as th
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback

class LoggedDQN(DQN):
    # Standard DQN that also records the loss and pre-clipping gradient norm
    def train(self, gradient_steps, batch_size=100):
        if not hasattr(self, "grad_norms"):
            self.grad_norms, self.losses = [], []
        original_clip = th.nn.utils.clip_grad_norm_

        def recording_clip(*args, **kwargs):
            norm = original_clip(*args, **kwargs)  # norm BEFORE clipping
            self.grad_norms.append(float(norm))
            return norm

        th.nn.utils.clip_grad_norm_ = recording_clip
        try:
            super().train(gradient_steps, batch_size)
        finally:
            th.nn.utils.clip_grad_norm_ = original_clip
        self.losses.append(float(self.logger.name_to_value["train/loss"]))

class DiagnosticsCallback(BaseCallback):
    # Writes one row of diagnostics to a CSV every `log_freq` steps
    def __init__(self, path, log_freq=2_000, sample_size=512, seed=0):
        super().__init__()
        self.path = path
        self.log_freq = log_freq
        self.sample_size = sample_size
        self.rng = np.random.default_rng(seed)  # does not disturb training RNG

    def _on_training_start(self):
        n = self.model.action_space.n
        self.action_counts = np.zeros(n, dtype=int)
        self.fields = [
            "step", "epsilon", "td_loss", "grad_norm_mean", "grad_norm_max",
            "q_mean", "q_max", "online_q_taken", "target_q", "td_error_abs",
        ] + [f"action_{i}" for i in range(n)]
        with open(self.path, "w", newline="") as file:
            csv.DictWriter(file, self.fields).writeheader()

    def _on_step(self):
        for action in self.locals["actions"]:
            self.action_counts[int(action)] += 1
        if self.num_timesteps % self.log_freq == 0:
            self._write_row()
        return True

    def _write_row(self):
        model = self.model
        row = {"step": self.num_timesteps, "epsilon": model.exploration_rate}

        # Empty until learning_starts has passed
        if getattr(model, "losses", None):
            row["td_loss"] = np.mean(model.losses)
            row["grad_norm_mean"] = np.mean(model.grad_norms)
            row["grad_norm_max"] = np.max(model.grad_norms)
            model.losses.clear()
            model.grad_norms.clear()

        buffer = model.replay_buffer
        indices = self.rng.integers(buffer.size(), size=self.sample_size)
        data = buffer._get_samples(indices)
        with th.no_grad():
            q = model.q_net(data.observations)
            taken = q.gather(1, data.actions.long())
            next_q = model.q_net_target(data.next_observations).max(1, keepdim=True).values
            discounts = getattr(data, "discounts", None)
            gamma = model.gamma if discounts is None else discounts
            target = data.rewards + (1 - data.dones) * gamma * next_q
        row.update(
            q_mean=q.mean().item(),
            q_max=q.max().item(),
            online_q_taken=taken.mean().item(),
            target_q=target.mean().item(),
            td_error_abs=(target - taken).abs().mean().item(),
        )

        # Fraction of each action since the previous row
        fractions = self.action_counts / self.action_counts.sum()
        row.update({f"action_{i}": f for i, f in enumerate(fractions)})
        self.action_counts[:] = 0

        with open(self.path, "a", newline="") as file:
            csv.DictWriter(file, self.fields).writerow(row)