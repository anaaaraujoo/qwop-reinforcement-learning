# Training and evaluating on the custom environment

Scripts for agents that must cope with changing bodies and a mid-episode cramp
that **they cannot observe**.

| File | Purpose |
|---|---|
| `custom_common.py` | Environment setup, observation settings and algorithm hyperparameters |
| `train_custom.py` | Trains agents (several algorithms and seeds in one command) |
| `eval_custom.py` | Evaluates trained models on a fixed set of scenarios |

## Design decisions

### What the agent sees

| Setting (`--observation`) | Extra values | Use |
|---|---|---|
| **`hidden_cramp`** (default) | torque, mass, gravity (63 in total) | **Main experiment** |
| `hidden_all` | none (60, as in the original environment) | Harder ablation; also the only setting that fits models trained on the original environment |
| `visible_cramp` | torque, mass, gravity, cramp flag and side (65) | Reference: a plain MLP can just react to the flag |

**Torque, mass and gravity are public; the cramp is not.** The reasons:

1. These values are constant within an episode, so they are context, like knowing
   which body you have. The cramp is a sudden event, which is the thing we want
   to test adaptation to.
2. A public baseline makes the cramp detectable: with the expected leg response
   known, a cramp shows up as a deviation from it. If everything is hidden, a
   weak body (torque 0.8) and a cramp (knee at 50%) look alike, so memory has to
   solve two inference problems at once.
3. Any difference between a memoryless and a recurrent agent can then be
   attributed to cramp inference, not to guessing the body.

`hidden_all` is the ablation that removes this help. The gravity shift in
the evaluation is hidden as well: the agent keeps seeing the original gravity.

### What is trained

| Algorithm | What it is | Why it is included |
|---|---|---|
| `ppo` | PPO, feed-forward | Baseline; policy gradient family |
| `ppo_stack` | PPO seeing its last 4 observations | Cheap memory |
| `recurrent_ppo` | PPO with an LSTM (sb3-contrib) | Learned memory |
| `dqn` | Plain DQN, as in part 1 (not in the main experiment) | Retraining part 1's algorithm on the randomised environment |
| `qrdqn` | Distributional Q-learning (sb3-contrib) | Off-policy; value-based family; best algorithm in qwop-gym's own experiments |

Hyperparameters (in `custom_common.py`) are starting points, not tuned values.
The QR-DQN ones are copied from `agents/dqn_agent.py`.

`--train-env` selects the training environment:

| Value | Training environment |
|---|---|
| `randomised` (default) | Random torque, mass and gravity, plus a cramp in 30% of episodes |
| `vanilla` | Nominal body, no cramp. Gives "trained on vanilla QWOP" models with the same observation size, so they can be tested on every scenario |
| `no_cramp` | Random torque, mass and gravity as in `randomised`, but never a cramp. An ablation: if agents trained like this still learn a gait that the part-1 agents do not, the body randomisation causes it, not the cramp. Models of the same kind are compared with `--observation hidden_cramp` (default) |

## Setup

```bash
uv add sb3-contrib          # QR-DQN and RecurrentPPO
uv add tensorboard          # optional: training curves in TensorBoard
```

Browser and driver paths come from `.env` as before.

## Relation to part 1

Part 1 trained on the original environment (`models/dqn`, `models/ppo`, results in
`results/`). Nothing here touches those files: part 2 writes only to
`models/custom/` and `results/custom/`.

- Part 1 models see the plain 60 values, which is `hidden_all`. `eval_custom.py`
  assumes this for any model without a `.json` settings file, and takes the
  algorithm from the file name (`ppo_seed_10.zip`, `dqn_seed_10.zip`). Their group
  label is `original-hidden_all/<algo>`, so they appear in the same tables and plot
  as the part 2 models. This shows how agents trained on the original game cope with
  the new scenarios, with no retraining.
- `--train-env vanilla` is different: it trains a **new** model inside the custom
  environment, on a nominal body without cramps, and sees 63 values. Use it when
  you need a vanilla-trained model with exactly the same inputs as the others.
- `dqn` is also available in `train_custom.py`, with the settings of
  `agents/dqn_agent.py`, if you want to retrain it on the randomised environment.
- Keep `frames_per_step=4`, `reduced_action_set=True` and the 1000-step limit the
  same as in part 1 (they are, in `custom_common.py`). Otherwise the part 1 models
  would be evaluated under different conditions from the ones they were trained in.

## Training

Measure the speed first with a short run:

```bash
uv run python -m experiments.train_custom --algo ppo --seeds 10 --timesteps 20000 --overwrite
```

Then the experiments, in this order (each seed opens its own browser, one after
another). Every experiment uses several algorithms, not only PPO:

| # | Question | Command | Runs |
|---|---|---|---|
| 1 | **Main:** how do the algorithms cope with a hidden cramp? | `--algo ppo ppo_stack recurrent_ppo qrdqn` | 4 x 3 seeds |
| 2 | Does training on the randomised environment help? | `--algo ppo qrdqn --train-env vanilla` | 2 x 3 |
| 3 | Does memory matter more when the body is hidden too? | `--algo ppo ppo_stack recurrent_ppo --observation hidden_all` | 3 x 3 |
| 4 | Reference: how much does seeing the cramp help? | `--algo ppo qrdqn --observation visible_cramp` | 2 x 3 |

```bash
uv run python -m experiments.train_custom --algo ppo ppo_stack recurrent_ppo qrdqn
uv run python -m experiments.train_custom --algo ppo qrdqn --train-env vanilla
uv run python -m experiments.train_custom --algo ppo ppo_stack recurrent_ppo --observation hidden_all
uv run python -m experiments.train_custom --algo ppo qrdqn --observation visible_cramp
```

Experiment 1 is the core. Do the others as time allows (3, then 2, then 4 is a
good order if you have to choose). Why these algorithms: `ppo` is the baseline,
`ppo_stack` and `recurrent_ppo` add short-term and learned memory, and `qrdqn` is
the off-policy, value-based alternative (a different algorithm family from PPO).
Without a cramp (experiment 2) memory has nothing to infer, so the memoryless
algorithms are enough there.

Defaults: seeds 10, 1010, 2010; 1,000,000 steps; episodes of at most 1000 steps.
A run refuses to overwrite an existing model unless you pass `--overwrite`.
Ctrl+C saves the model as it is.

Outputs (`RUN` is `<train-env>-<observation>`):

```
models/custom/RUN/<algo>_seed_<seed>.zip     the model
models/custom/RUN/<algo>_seed_<seed>.json    its settings (algorithm, observation, ...)
results/custom/RUN/<algo>/seed_<seed>/
    train.monitor.csv     reward, length and distance of every training episode
    episodes.csv          the same episodes with the sampled body and cramp details
    checkpoints/          a model every 50,000 steps, plus meta.json
    tb/                   TensorBoard logs (if tensorboard is installed)
results/custom/RUN/<algo>/plots/    training curves across seeds
```

## Evaluation

```bash
uv run python -m experiments.eval_custom --models "models/custom/*/*.zip"
uv run python -m experiments.eval_custom --models "models/custom/*/*.zip" --scenarios nominal cramp_both --episodes 20
```

Pass patterns in quotes; the script expands them. Models without a settings file are
assumed to come from part 1 (see the next section).

Checkpoints can be evaluated the same way (`--models "results/custom/*/*/seed_*/checkpoints/*_steps.zip"`),
which gives performance against training steps.

### Protocol

- The policy is deterministic (the most likely action for PPO, the greedy action
  for QR-DQN).
- Every model plays every scenario with the **same environment seed**, which is
  different from all training seeds. Body and cramp draws depend only on that
  seed, so all models face the same situations.
- The summary averages the episodes of each training seed, then reports the mean
  and 95% confidence interval **across training seeds** (t distribution).
  With 3 seeds the interval is wide: the t factor is 4.3.

### Scenarios

| Scenario | What happens |
|---|---|
| `nominal` | Nominal body, no cramp |
| `randomised` | Random body, no cramp |
| `hard_corner` | Weak (0.8), heavy (1.1), high gravity (1.3) |
| `cramp_left`, `cramp_right`, `cramp_both` | Nominal body; knees drop to 50% at step 100 |
| `cramp_severe` | Both knees drop to 20% at step 100 (outside the training distribution) |
| `gravity_shift` | Gravity ×1.4 at step 150, not visible to the agent |
| `train_distribution` | What the agent saw in training |

Edit `SCENARIOS`, `CRAMP_STEP` and the shift step at the top of `eval_custom.py`
if needed. A forced cramp only happens if the runner is still up at that step:
check the `cramp_happened` column of `episodes.csv`, and consider that a
model which falls early avoids the cramp.

Outputs in `results/custom/eval/`: `episodes.csv` (one row per episode),
`summary.csv` and `plots/max_distance_by_scenario.png`.

## Tuning hyperparameters

The values in `custom_common.py` are starting points. `--set` changes them from the
command line, and `--tag` gives the variant its own folders, so it never replaces
the default runs (`--set` without `--tag` is refused):

    uv run python -m experiments.train_custom --algo ppo --timesteps 500000 \\
        --tag lr1e-4 --set learning_rate=1e-4
    uv run python -m experiments.train_custom --algo ppo --timesteps 500000 \\
        --tag lrlinear --set learning_rate=linear:3e-4
    uv run python -m experiments.train_custom --algo ppo --tag small \\
        --set policy_kwargs.net_arch=[64,64] ent_coef=0.02

`linear:X` is a learning rate that falls linearly from X to 0. Names are checked, so
a typo is an error. The settings are stored in the `.json` file of each model.
Models of a variant are found by the usual glob (`models/custom/*/*.zip`) and appear
in the tables as a separate group, e.g. `randomised-hidden_cramp-lrlinear/ppo`.
Compare variants with the same seeds and step budget as the default.

## Did the training work?

`ep_rew_mean` in the training log is a poor guide: most of the reward is a time
cost per step, so an agent that survives longer without moving forward gets a
*worse* number. Judge learning by distance:

1. **Curves.** `uv run python -m experiments.plot_distance` draws the rolling
   mean distance per episode against training steps, one line per seed plus the
   mean (`results/custom/plots/distance_<run>.png`), and prints the first and last
   values. A run that learns climbs and the seeds roughly agree. The distance is
   the one at the end of each training episode, which includes exploration noise.
2. **Baselines.** A distance only means something next to what no learning
   achieves. `--baselines random idle` adds a random policy (three policy seeds,
   so it has a confidence interval) and a policy that never presses a key to the
   evaluation tables, through the same scenarios:

       uv run python -m experiments.eval_custom --models "models/custom/*/*.zip" \\
           --baselines random idle --scenarios nominal cramp_both

   A trained agent should clearly beat `random`. If it does not, it has not learned.
3. **Look at it.** `uv run python -m experiments.watch_custom MODEL.zip` replays a
   saved model in the visible game (add `--scenario cramp_both` to see a cramp).
   It shows whether the runner moves forward or only stays upright.

A quick check before the long runs: train PPO for 100 000 steps (about 6 minutes),
plot the curve and evaluate against the baselines.

## Things to know

- **Not yet run against the real game.** The code is tested on qwop-gym's mock
  client (`uv run pytest`), which covers the plumbing for all four algorithms, but
  not learning, speed or the browser.
- **Speed.** One browser per run, so runs are sequential. Check steps per second
  before choosing the number of steps and seeds.
- **Fairness.** The algorithms differ in capacity and update schedule. Treat
  hyperparameters as part of the comparison, and report them (they are saved in
  each `.json` file).
- The `distance` in the tables is the maximum over the episode, as in
  `experiments/utils.py`.
