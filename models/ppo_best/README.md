# PPO Best Model (`final_sens_ent_0001`)

- **Reference model:** `ppo_best.zip` (copied from `ppo_seed_1010.zip`, 500k timesteps)
- **Alternative model:** `ppo_seed_2010.zip` (500k timesteps)
- **Key tuned hyperparameter:** `ent_coef = 0.001` (`learning_rate = 0.00025`, `clip_range = 0.1`, `n_epochs = 4`, `gamma = 0.99`, `gae_lambda = 0.95`)
- **Final 500k average (3 seeds):** `last100_mean_avg = 22.65` (std = `23.31`), `last100_dist_avg = 61.73`, `dist_max_best = 105.10`, `rew_max_best = 99.00`
- **Reference seed (`seed_1010`):** `last100_mean = 47.78`, `last100_dist_mean = 98.04`, `dist_max = 105.10`, `len_last100_mean = 881.57`
