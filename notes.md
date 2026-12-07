# QWOP - Reinforcement Learning Project

## Objective
Develop an autonomous agent capable of controlling the QWOP game character using Reinforcement Learning

## Research questions
- Can a Reinforcement Learning agent learn how to play QWOP without human demonstration?
- What is the best performing algorithm?
- How does the action-space design affect training?
- Does reward shaping improve training?
- Can an agent learn to run long distances?

## Environment description
- Fully observable
- Discrete actions

## Algorithms to implement
- Random (purely as a baseline)
- Deep Q-Network (DQN)
- Advantage Actor-Critic (A2C)
- Proximal Policy Optimization (PPO)

## Evaluation protocol
Use the same protocol for every algorithm to ensure statistical relevant results:

- **Multiple seeds**: at least 5-10 independent training runs per algorithm
- **Independent evaluation**: evaluate the learned policy, not the behavior/exploration policy. For DQN, evaluate greedily with ϵ=0; for PPO/A2C, state whether you use deterministic mean actions or stochastic sampling
- **Enough evaluation episodes**: 10–30 episodes per checkpoint, ideally on held-out environment seeds
- Use the environment **steps on the x-axis**, not episodes, because their length can easily differ
- **Report uncertainty**: mean and 95% confidence interval across seeds
- **Random baseline**: evaluate an `baseline.py` with the same number of episodes and seeds, overlay it as a dashed horizontal line or include it as a reference algorithm 

## Performance metrics - across algorithms, except random policy

|Metric|Information|Plot|
|---|---|---|
|Final evaluation return|Converged policy quality|Violin plot or boxplot per algorithm, plus mean +- 95% CI|
|Sample efficiency|Steps needed to reach the target|Steps-to-threshold bar plot; area under the learning curve|
|Sucess rate|Task-specific reliability|Success-rate curve vs steps; final success-rate bar plot|
|Episode length/time-to-goal ratio|Efficiency|Distribution plot or curve vs steps|
|Normalized score vs random|$(R_{agent} - R_{random})/(R_{expert} - R_{random})$|Bar plot or learning curve with random = 0|
|Stability across seeds|Variance, worst-case run, catastrophic drops|Seed traces; shaded CI; min/median/IQM|

**Simpler metrics**

- Total reward per episode
- Maximum achieved distance per episode
- Episode length
- Cumulative reward progression
- Rolling mean reward (average of rewards over a sliding window of recent episodes)
- Average reward at each timestep
- Hyperparameter sensitivity plots


## Algorithm-specific metrics
### Deep Q-Network (DQN)

|Parameter|Information|Plot|
|---|---|---|
|TD loss / MSE Bellman error|Whether Q-learning updates are stable|TD loss vs steps|
|Mean and max Q-value|Detects Q-value explosion or collapse|Q-value mean/quantiles vs steps|
|Target Q-value|Checks bootstrapping stability|Target Q vs online Q
Exploration rate ϵ|Confirms exploration schedule is followed|ϵ vs steps|
|Replay buffer size/train frequency|Off-policy data reuse and update-to-data ratio|Report as hyperparameters; ablation plots|
|Gradient norm|Detects exploding/vanishing gradients|Gradient norm vs steps|
|Action distribution|Detects premature policy collapse|Action histogram over training|

### Advantage Actor-Critic (A2C)

|Parameter|Information|Plot|
|---|---|---|
|Policy loss|Actor optimization health|Policy loss vs steps|
|Value loss|Critic fit quality|Value loss vs steps|
|Explained variance|Critic quality; lower or negative values indicate poor value estimates|Explained variance vs steps|
|Policy entropy|Exploration collapse or excessive randomness|Entropy vs steps|
|Advantage mean/std|Variance of the policy-gradient signal|Advantage std vs steps|
|Gradient norm|Update stability|Gradient norm vs steps|
|n-step return statistics|Bootstrap bias/variance trade-off|Return distribution or n-step value plot|

### Proximal Policy Optimization (PPO)

|Parameter|Information|Plot|
|---|---|---|
|Approximate KL divergence|How much the policy changes per update; PPO should keep it controlled|`approx_kl` vs steps|
|Clip fraction|Fraction of surrogate loss that was clipped; sustained high values suggest updates are too aggressive| `clip_fraction` vs steps|
|Policy gradient loss|Policy optimization health|Policy loss vs steps|
|Value loss|Critic fit quality|Value loss vs steps|
|Entropy loss/policy entropy|Exploration vs premature determinism|Entropy vs steps|
|Explained variance|How well the critic predicts returns; 1 is perfect, 0 is no better than predicting zero, negative is worse
|Explained variance vs steps|
|Action standard deviation (continuous actions)|Policy stochasticity|Std vs steps|
|Gradient norm|Stability of updates|Gradient norm vs steps|

NOTE: These are standard stable-baselines3 logged quantities - `approx_kl`, `clip_fraction`, `entropy_loss`, `explained_variance`, `policy_gradient_loss`, and `value_loss`.

## Project's structure
(can be updated)

``` text
qwop-rl/
│
├── agents/
│   ├── diagnosis/
│   │   ├── dqn_diagnosis.py
│   │   ├── ppo_diagnosis.py
│   │   └── a2c_diagnosis.py
│   │
│   ├── __init__.py
│   ├── random_agent.py
│   ├── dqn_agent.py
│   ├── a2c_agent.py
│   └── ppo_agent.py
│
├── experiments/
│   ├── __init__.py
│   ├── baseline.py
│   ├── dqn.py
│   ├── a2c.py
│   ├── ppo.py
│   └── utils.py
│
├── results/
│   ├── random/
│   ├── dqn/
│   ├── a2c/
│   └── ppo/
│
├── models/
│   ├── dqn/
│   ├── a2c/
│   └── ppo/
│
├── notebooks/
│   └── analysis.ipynb
│
├── main.py
├── requirements.txt
└── README.md
```

## To implement

- Change and shape the reward function
- Always add a bit of visualization for each model so we can analyse their game strategy (are they running or just dragging, for example)
- Environmental changes to increase the game's difficulty and the algorithm's robustness. For example we might:

    - Change the leg's size randomly
    - Give the character muscle spasms in the middle of the episode
    - Change the gravity
    - Ocasional key (Q, W, O, P) failiures