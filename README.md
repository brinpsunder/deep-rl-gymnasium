# Deep RL with Gymnasium — DQN vs DDQN

Implementing and comparing **DQN** (Deep Q-Network) and **DDQN** (Double DQN) across three classic control environments from [Gymnasium](https://gymnasium.farama.org/). All agents are built from scratch in PyTorch with no high-level RL libraries.

---

## Environments

| Environment | Observation | Actions | Task |
|---|---|---|---|
| **LunarLander-v3** | 8-dim continuous | 4 discrete | Land between flags without crashing |
| **CartPole-v1** | 4-dim continuous | 2 discrete | Balance a pole for 500 steps |
| **Acrobot-v1** | 6-dim continuous | 3 discrete | Swing underactuated arm above threshold |

---

## Results

| Environment | Algorithm | Episodes to Solve | Target Score |
|---|---|---|---|
| LunarLander | DQN | **825** | avg ≥ 250 |
| LunarLander | DDQN | > 1000 | avg ≥ 200 |
| CartPole | DQN | 215 | avg ≥ 195 |
| CartPole | **DDQN** | **131** | avg ≥ 195 |
| Acrobot | DQN | 775 | avg ≥ −100 |
| Acrobot | **DDQN** | **769** | avg ≥ −100 |

DDQN converges faster on CartPole and Acrobot. On LunarLander, vanilla DQN was more stable in this run — consistent with the literature showing DDQN's advantage is environment-dependent.

---

## Demos

### Lunar Lander

| DQN | DDQN |
|---|---|
| ![LunarLander DQN](assets/lunar_lander_dqn.gif) | ![LunarLander DDQN](assets/lunar_lander_ddqn.gif) |

### CartPole

| DQN | DDQN |
|---|---|
| ![CartPole DQN](assets/cartpole_dqn.gif) | ![CartPole DDQN](assets/cartpole_ddqn.gif) |

### Acrobot

| DQN | DDQN |
|---|---|
| ![Acrobot DQN](assets/acrobot_dqn.gif) | ![Acrobot DDQN](assets/acrobot_ddqn.gif) |

---

## Architecture

Both agents share the same two-layer feedforward Q-network:

```
Input (state_dim) → Linear(128) → ReLU → Linear(action_dim)
```

| Component | Value |
|---|---|
| Hidden units | 128 |
| Optimizer | Adam (default lr) |
| Discount γ | 0.99 |
| Replay buffer | 10 000 transitions |
| Batch size | 64 |
| ε start / min / decay | 1.0 / 0.01 / 0.995 |
| Target network sync | every 10 episodes |

---

## DQN vs DDQN — The Key Difference

**DQN** uses the same network to both *select* and *evaluate* the next action, which introduces an upward bias in Q-value estimates:

```python
# DQN target
target = r + γ * target_net(ns).max(1)[0]
```

**DDQN** decouples selection from evaluation — the online network picks the action, the target network scores it — eliminating the maximisation bias:

```python
# DDQN target
next_actions = q_net(ns).argmax(1)                          # online net selects
next_q       = target_net(ns).gather(1, next_actions.unsqueeze(1)).squeeze()  # target net scores
target       = r + γ * next_q
```

One line of logic, measurably better convergence.

---

## Setup

```bash
pip install -r requirements.txt
jupyter notebook deep_rl_gymnasium.ipynb
```

Requires Python ≥ 3.10. GPU optional — all experiments were run on CPU.

`requirements.txt`:
```
gymnasium[box2d]>=0.29.0
numpy>=1.24.0
torch>=2.0.0
matplotlib>=3.7.0
imageio>=2.31.0
ipython>=8.12.0
```

---

## Repository Structure

```
.
├── deep_rl_gymnasium.ipynb   # full implementation + training + evaluation
├── requirements.txt
└── assets/
    ├── lunar_lander_dqn.gif
    ├── lunar_lander_ddqn.gif
    ├── cartpole_dqn.gif
    ├── cartpole_ddqn.gif
    ├── acrobot_dqn.gif
    └── acrobot_ddqn.gif
```
