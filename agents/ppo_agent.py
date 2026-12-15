from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from agents.diagnosis.ppo_diagnosis import LoggedPPO

class PPOAgent:
    def __init__(self, env, seed, log_dir):
        self.log_dir = log_dir
        self.log_dir.mkdir(parents=True, exist_ok=True)
        # Logs reward, length and final distance of every TRAINING episode
        env = Monitor(env, str(log_dir / "train"), info_keywords=("distance",))
        self.seed = seed
        self.model = LoggedPPO(
            policy="MlpPolicy",
            env=env,
            learning_rate=2.5e-4,
            n_steps=128,
            batch_size=64,
            n_epochs=4,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.1,
            clip_range_vf=None,
            ent_coef=0.01,
            vf_coef=0.5,
            max_grad_norm=0.5,
            seed=seed,
            verbose=1
        )
        self.model.diagnostics_path = log_dir / "diagnostics.csv"

    def train(self, total_timesteps):
        checkpoints = CheckpointCallback(
            save_freq=50_000,
            save_path=str(self.log_dir / "checkpoints"),
            name_prefix="ppo",
        )
        self.model.learn(total_timesteps=total_timesteps, callback=checkpoints)

    def reset(self, seed=None):
        pass

    def act(self, observation):
        action, _ = self.model.predict(observation, deterministic=True)
        return int(action)

    def save(self, path):
        self.model.save(path)