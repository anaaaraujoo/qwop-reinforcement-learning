from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from agents.diagnosis.a2c_diagnosis import LoggedA2C, DiagnosticsCallback
from stable_baselines3.common.sb2_compat.rmsprop_tf_like import RMSpropTFLike

class A2CAgent:
    def __init__(self, env, seed, log_dir):
        self.log_dir = log_dir
        self.log_dir.mkdir(parents=True, exist_ok=True)
        # Logs reward, length and final distance of every TRAINING episode
        env = Monitor(env, str(log_dir / "train"), info_keywords=("distance",))
        self.seed = seed
        self.model = LoggedA2C(
            policy="MlpPolicy",
            env=env,
            learning_rate=1e-4,
            n_steps=128,
            gamma=0.99,
            gae_lambda=0.95,
            ent_coef=0.01,
            vf_coef=0.5,
            max_grad_norm=0.5,
            rms_prop_eps=1e-5,
            use_rms_prop=True,
            normalize_advantage=True,
            policy_kwargs=dict(
                optimizer_class=RMSpropTFLike,
                optimizer_kwargs=dict(eps=1e-5),
                net_arch=[128, 128],
            ),
            seed=seed,
            verbose=1,
        )

    def train(self, total_timesteps):
        checkpoints = CheckpointCallback(
            save_freq=50_000,
            save_path=str(self.log_dir / "checkpoints"),
            name_prefix="a2c",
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