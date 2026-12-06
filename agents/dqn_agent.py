# Article reference: https://web.stanford.edu/class/psych209/Readings/MnihEtAlHassibis15NatureControlDeepRL.pdf
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from agents.diagnosis.dqn_diagnosis import LoggedDQN, DiagnosticsCallback

class DQNAgent:
    def __init__(self, env, seed, log_dir):
        self.log_dir = log_dir
        self.log_dir.mkdir(parents=True, exist_ok=True)
        # Logs reward, length and final distance of every TRAINING episode
        env = Monitor(env, str(log_dir / "train"), info_keywords=("distance",))
        self.seed = seed
        self.model = LoggedDQN(
            policy="MlpPolicy",
            env=env,
            learning_rate=1e-4,
            buffer_size=100_000,
            learning_starts=10_000,
            batch_size=64,
            gamma=0.99,
            train_freq=4,
            gradient_steps=1,
            exploration_fraction=0.3,
            exploration_initial_eps=1.0,
            exploration_final_eps=0.05,
            target_update_interval=2_000,
            policy_kwargs=dict(net_arch=[256, 256]),
            seed=seed,
            verbose=1
        )

    def train(self, total_timesteps):
        checkpoints = CheckpointCallback(
            save_freq=50_000,
            save_path=str(self.log_dir / "checkpoints"),
            name_prefix="dqn",
        )
        diagnostics = DiagnosticsCallback(self.log_dir / "diagnostics.csv", seed=self.seed)
        self.model.learn(total_timesteps=total_timesteps, callback=[checkpoints, diagnostics])

    def reset(self, seed=None):
        pass

    def act(self, observation):
        action, _ = self.model.predict(observation, deterministic=True)
        return int(action)

    def save(self, path):
        self.model.save(path)