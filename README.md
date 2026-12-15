# QWOP Reinforcement Learning

A Reinforcement Learning project exploring how different algorithms learn to play **QWOP**, the physics-based running game developed by Bennett Foddy.

The project investigates the performance of different Deep Reinforcement Learning algorithms, the impact of environment customisation, and the effects of hyperparameter tuning and reward shaping on learning performance.

## Project Overview

The objective is to train an agent capable of controlling a runner and completing the 100-metre race using only the four available controls: **Q, W, O and P**.

Using [Gymnasium](https://gymnasium.farama.org/) and [Stable-Baselines3](https://stable-baselines3.readthedocs.io/), we implement and evaluate several reinforcement learning approaches.

### Algorithms

The following algorithms were investigated:

- **Random Agent:** Baseline providing a reference for non-learning behaviour.
- **DQN (Deep Q-Network):** Value-based reinforcement learning.
- **QR-DQN (Quantile Regression DQN):** Distributional reinforcement learning.
- **PPO (Proximal Policy Optimization):** Policy-gradient method using a clipped objective.
- **A2C (Advantage Actor-Critic):** Synchronous actor-critic method.

## Environment

The project uses [`qwop-gym`](https://github.com/smanolloff/qwop-gym), a Gymnasium-compatible implementation of QWOP.

Two main environment configurations were considered:

- **Original environment:** The standard QWOP dynamics.
- **Custom environment:** Introduces body randomisation and muscle cramps to investigate robustness and generalisation.

The custom environment includes different cramp configurations, allowing agents to be evaluated under increasingly challenging conditions.

## Experiments

The experiments are organised into four main areas:

### 1. Baseline and Algorithm Comparison

Initial experiments establish a random baseline and compare DQN, PPO and A2C on the original environment.

### 2. Environment Customisation

Investigates whether training with randomised body parameters and muscle cramps improves robustness, particularly when evaluated under modified dynamics.

### 3. Hyperparameter Tuning

Explores the impact of selected hyperparameters, including:

- Learning rate and learning-rate schedules.
- Discount factor.
- Entropy coefficient.
- Target network update frequency.
- Number of quantiles in QR-DQN.
- Training duration.

### 4. Reward Shaping

Implements potential-based reward shaping to encourage an upright torso posture while preserving the optimal policy.

## Experimental Methodology

To account for randomness in training, each configuration is evaluated across multiple independent seeds.

Experiments use training budgets ranging from 200,000 to 1,000,000 timesteps, with three independent runs per configuration.

Performance is assessed using:

- **Maximum distance:** Furthest distance reached by the agent.
- **Average distance:** Mean distance achieved across evaluation episodes.
- **Finish rate:** Proportion of runs that successfully complete the 100-metre race.
- **Reward:** Cumulative reward obtained during training and evaluation.
- **Episode length:** Number of steps before termination.

Results are analysed using learning curves and comparisons across seeds and configurations.

## Installation

Clone the repository:

```bash
git clone https://github.com/anaaaraujoo/qwop-reinforcement-learning.git
cd qwop-reinforcement-learning
```

Create and activate a virtual environment:

```bash
python -m venv qwop_env
```

On Windows:

```powershell
.\qwop_env\Scripts\activate
```

On Linux/macOS:

```bash
source qwop_env/bin/activate
```

Install the dependencies:

```bash
pip install qwop-gym==1.0.1
pip install stable-baselines3
pip install gymnasium
pip install numpy pandas matplotlib
```

Additional dependencies may be required depending on the selected environment configuration and algorithm.

## Running Experiments

Run experiments from the repository root directory to ensure that Python imports and project paths are resolved correctly.

Individual experiment configurations and training parameters can be adjusted in their respective experiment scripts.
