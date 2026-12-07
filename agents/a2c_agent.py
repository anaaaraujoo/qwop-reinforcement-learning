import csv
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch as th
from stable_baselines3 import A2C

SB3_METRICS = [
    "policy_loss",
    "value_loss",
    "entropy_loss",     # = -mean(entropy), the term added to the loss
    "policy_entropy",   # = +mean(entropy), the actual exploration level
    "explained_variance",
    "learning_rate",
]


class LoggedA2C(A2C):
    # Standard SB3 A2C that writes one CSV row of diagnostics per update
    diagnostics_path = None  # set before calling learn()

    def train(self):
        grad_norms = []
        original_clip = th.nn.utils.clip_grad_norm_

        def recording_clip(*args, **kwargs):
            norm = original_clip(*args, **kwargs)  # norm BEFORE clipping
            grad_norms.append(float(norm))
            return norm

        th.nn.utils.clip_grad_norm_ = recording_clip
        try:
            super().train()
        finally:
            th.nn.utils.clip_grad_norm_ = original_clip

        if self.diagnostics_path is not None:
            self._write_row(grad_norms)

    def _write_row(self, grad_norms):
        buffer = self.rollout_buffer
        row = {"step": self.num_timesteps}
        # .get(...) instead of direct access: some metrics (e.g. policy_entropy
        # with SDE policies) are only logged under certain configurations.
        row.update({m: self.logger.name_to_value.get(f"train/{m}", np.nan)
                    for m in SB3_METRICS})
        row.update(
            grad_norm_mean=np.mean(grad_norms),
            grad_norm_max=np.max(grad_norms),
            value_mean=buffer.values.mean(),
            value_max=buffer.values.max(),
            return_mean=buffer.returns.mean(),
            return_std=buffer.returns.std(),
            advantage_mean=buffer.advantages.mean(),
            advantage_std=buffer.advantages.std(),
        )
        actions = buffer.actions.astype(int).ravel()
        fractions = np.bincount(actions, minlength=self.action_space.n) / len(actions)
        row.update({f"action_{i}": f for i, f in enumerate(fractions)})

        # Start a new file on the first update, then append
        first = self.num_timesteps <= self.n_steps * self.n_envs
        with open(self.diagnostics_path, "w" if first else "a", newline="") as file:
            writer = csv.DictWriter(file, row.keys())
            if first:
                writer.writeheader()
            writer.writerow(row)


def plot_a2c_diagnostics(output_dir, plots_dir):
    # One line per seed, read from seed_*/diagnostics.csv
    logs = {p.parent.name: pd.read_csv(p)
            for p in sorted(output_dir.glob("seed_*/diagnostics.csv"))}
    if not logs:
        return
    plots_dir.mkdir(parents=True, exist_ok=True)

    # Each entry maps a plot name -> list of columns drawn on that axis.
    # Single-metric plots get one line; paired plots get solid/dashed.
    figures = {m: [m] for m in SB3_METRICS}
    figures["grad_norm"]        = ["grad_norm_mean", "grad_norm_max"]
    figures["value_vs_return"]  = ["value_mean", "return_mean"]
    figures["value_max"]        = ["value_max"]
    figures["return_stats"]     = ["return_mean", "return_std"]
    figures["advantage_stats"]  = ["advantage_mean", "advantage_std"]

    for name, columns in figures.items():
        plt.figure(figsize=(10, 5))
        for seed, data in logs.items():
            for column, style in zip(columns, ["-", "--", ":", "-."]):
                plt.plot(data["step"], data[column], style,
                         label=f"{seed} {column}")
        plt.xlabel("Training steps")
        plt.ylabel(name)
        plt.title(f"A2C diagnostics - {name}")
        plt.grid()
        plt.legend()
        plt.savefig(plots_dir / f"diag_{name}.png")
        plt.close()

    for seed, data in logs.items():
        actions = [c for c in data.columns if c.startswith("action_")]
        plt.figure(figsize=(10, 5))
        plt.stackplot(data["step"], data[actions].T.values, labels=actions)
        plt.xlabel("Training steps")
        plt.ylabel("Fraction of actions")
        plt.title(f"A2C action distribution - {seed}")
        plt.legend(loc="center left", bbox_to_anchor=(1, 0.5))
        plt.savefig(plots_dir / f"diag_actions_{seed}.png", bbox_inches="tight")
        plt.close()