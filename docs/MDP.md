# Markov Decision Process Formulation

**Document Version:** 1.0  
**Last Updated:** December 20, 2025

This document provides a formal specification of the Markov Decision Process (MDP) used in RL-tunes-LR for adaptive learning rate scheduling. The MDP framework enables reinforcement learning agents to learn optimal learning rate adjustment policies through interaction with the training environment.

---

## Table of Contents

- [Overview](#overview)
- [MDP Components](#mdp-components)
  - [State Space](#state-space)
  - [Action Space](#action-space)
  - [Reward Function](#reward-function)
  - [Transition Dynamics](#transition-dynamics)
  - [Episode Structure](#episode-structure)
- [Policy Representation](#policy-representation)
- [Learning Objective](#learning-objective)
- [Implementation Notes](#implementation-notes)

---

## Overview

The learning rate scheduling problem is formulated as a finite-horizon MDP where:
- An **agent** observes the current training state of a CNN
- The **agent** selects a learning rate multiplier
- The **environment** trains the CNN for one epoch with the adjusted learning rate
- The **agent** receives a reward based on training progress

This formulation allows the agent to learn a policy that maps training states to optimal learning rate adjustments.

### Problem Context

**Goal**: Learn a policy π that maximizes cumulative reward over training episodes by adaptively adjusting the learning rate.

**Assumption**: The learning rate scheduling problem exhibits Markovian properties - the current state contains sufficient information to make optimal decisions without requiring the full history.

---

## MDP Components

### State Space

The state space **S** represents the current training status of the CNN. Two configurations are available:

#### Base State (7 dimensions)

```
s_base = [s₁, s₂, s₃, s₄, s₅, s₆, s₇]
```

Where:
- **s₁**: Normalized epoch number
  - Range: [0, 1]
  - Formula: `epoch / max_epochs`
  - Purpose: Indicates training progress

- **s₂**: Current validation loss
  - Range: [0, ∞)
  - Raw value (unnormalized in state vector)
  - Purpose: Primary optimization target

- **s₃**: Current validation accuracy
  - Range: [0, 1]
  - Purpose: Model performance on unseen data

- **s₄**: Current training accuracy
  - Range: [0, 1]
  - Purpose: Model performance on training data

- **s₅**: Current learning rate
  - Range: [1e-8, ∞)
  - Raw value (unnormalized)
  - Purpose: Current optimizer learning rate

- **s₆**: Validation loss delta
  - Range: (-∞, ∞)
  - Formula: `val_loss[t-1] - val_loss[t]`
  - Purpose: Recent improvement trend

- **s₇**: Generalization gap
  - Range: (-∞, ∞)
  - Formula: `train_loss[t] - val_loss[t]`
  - Purpose: Overfitting indicator

#### Enhanced State (22 dimensions)

```
s_enhanced = [s_base; a_history_5; a_history_10]
```

Where:
- **s_base**: 7-dimensional base state (above)
- **a_history_5**: Last 5 actions (LR multipliers)
  - Range: [0.5, 1.5]⁵
  - Starts with 1.0 and is padded with the oldest action
  - Purpose: Short-term action memory
- **a_history_10**: Last 10 actions (LR multipliers)
  - Range: [0.5, 1.5]¹⁰
  - Starts with 1.0 and is padded with the oldest action
  - Purpose: Medium-term action memory

**State Normalization**

All states are normalized using running standardization:

```
s_normalized[i] = (s[i] - μ[i]) / (σ[i] + ε)
```

Where:
- μ[i]: Running mean of feature i (Welford's algorithm)
- σ[i]: Running standard deviation of feature i
- ε: Small constant for numerical stability (1e-8)

**State Space Cardinality**: Continuous, |S| = ℝ⁷ or ℝ²²

---

### Action Space

The action space **A** consists of continuous learning rate multipliers:

```
A = [a_min, a_max] ⊂ ℝ
```

Where:
- **a_min = 0.5**: Minimum LR multiplier (halve learning rate)
- **a_max = 1.5**: Maximum LR multiplier (increase by 50%)
- **a ∈ [0.5, 1.5]**: Continuous range

**Action Application**

Given current learning rate LR(t) and selected action a(t):

```
LR(t+1) = a(t) × LR(t)
LR(t+1) = max(LR(t+1), 1e-8)  # Numerical underflow protection
```

**Design Rationale**:
- Multiplicative adjustments maintain scale-invariance
- Range [0.5, 1.5] allows both reduction and increase
- No hard clipping enables exploration of full LR space
- Continuous actions allow fine-grained control

**Action Space Cardinality**: Continuous, |A| = ℝ

---

### Reward Function

The reward function **R(s, a, s')** quantifies the quality of a learning rate adjustment. Two versions are implemented:

#### Reward Function v2 (Default)

Log-based reward with deadband filtering and gap penalty:

```
R(s, a, s') = w_val × r_val + w_train × r_train - w_gap × r_gap
```

**Validation Improvement Component**:
```
r_val_raw = log(val_loss[t-k] + ε) - log(val_loss[t] + ε)
r_val = max(0, r_val_raw - deadband)
```

**Training Improvement Component**:
```
r_train = log(train_loss[t-k] + ε) - log(train_loss[t] + ε)   (no deadband)
```

**Generalization Gap Penalty**:
```
gap = |val_loss[t] - train_loss[t]|
r_gap = max(0, gap - gap_tolerance)
```

**Default Hyperparameters**:
- k = 5 (lookback window)
- w_val = 0.8 (validation weight)
- w_train = 0.1 (training weight)
- w_gap = 0.2 (gap penalty weight)
- deadband = 0.01 (noise threshold)
- gap_tolerance = 0.05 (overfitting tolerance)
- ε = 1e-8 (numerical stability)

**Properties**:
- Scale-invariant (logarithmic differences)
- Noise-robust (deadband filtering)
- A rising validation loss counts as zero, so it is not penalized directly (see the [report](https://nawfel-9.github.io/RL-tunes-LR/report/training/))
- Overfitting-aware (gap penalty)
- Unbounded: R ∈ (-∞, ∞), typically R ∈ [-2, 2]

#### Reward Function v1 (Legacy)

Relative improvement with a gap penalty:

```
r_val = (val_loss[t-1] - val_loss[t]) / val_loss[t-1]
r_train = (train_loss[t-1] - train_loss[t]) / train_loss[t-1]
gap = |train_loss[t] - val_loss[t]|
R = clip(0.6 × r_val + 0.1 × r_train - 0.3 × gap, -1, 1)
```

**Use Case**: Backward compatibility testing only.

---

### Transition Dynamics

The transition function **P(s' | s, a)** describes how the state evolves given the current state and action.

#### Deterministic Transition (Given Action)

The transition is deterministic given the action:

```
s'[1] = (epoch + 1) / max_epochs
s'[2] = val_loss_new
s'[3] = val_acc_new
s'[4] = train_acc_new
s'[5] = a × s[5]
s'[6] = s[2] - s'[2]
s'[7] = train_loss_new - val_loss_new
```

Where `val_loss_new`, `val_acc_new`, `train_acc_new` are obtained by:
1. Applying action to learning rate: `LR_new = a × LR_current`
2. Training CNN for one epoch with `LR_new`
3. Evaluating on validation set

#### Stochastic Elements

While the state update given metrics is deterministic, the underlying CNN training introduces stochasticity:
- Stochastic gradient descent
- Random mini-batch sampling
- Data augmentation (if enabled)
- Weight initialization (at episode start)

**Markov Property**: The state s(t) contains sufficient statistics to predict s(t+1) without requiring full history h(0:t).

---

### Episode Structure

#### Episode Definition

An **episode** consists of training a CNN from scratch with the agent controlling the learning rate:

```
Episode τ = {(s₀, a₀, r₁, s₁), (s₁, a₁, r₂, s₂), ..., (s_T-1, a_T-1, r_T, s_T)}
```

Where:
- T: Episode length (variable due to early stopping)
- s₀: Initial state (after CNN initialization)
- s_T: Terminal state

#### Initial State s₀

At the beginning of each episode:
1. CNN weights are randomly reinitialized
2. Optimizer is reset with base learning rate LR₀ = 1e-3
3. Initial validation evaluation performed
4. Initial state constructed with:
   - epoch = 0
   - val_loss, val_acc from initial evaluation
   - train_acc = val_acc (bootstrap)
   - LR = LR₀
   - val_delta = 0
   - gap = 0
   - action_history = [1.0, 1.0, ..., 1.0] (neutral)

#### Terminal Conditions

An episode terminates when any of the following conditions is met:

**1. Maximum Epochs Reached**
```
epoch ≥ max_epochs
```

**2. Early Stopping Triggered**
```
patience_counter ≥ patience_threshold
```

Where:
- `patience_counter` increments each epoch without validation loss improvement
- Default: `patience_threshold = 20`

**3. Accuracy Target Reached** (optional, off by default)

Set with `--accuracy_target`. The agent receives a bonus of 1.0 at that step. Leave it off when comparing final accuracies, because it ends every run, baselines included, at the same accuracy.

**Terminal Reward**: Apart from that bonus, no special terminal reward (standard reward at final step).

**Episode Reset**: After termination, agent retains learned policy but CNN is reinitialized for next episode.

---

## Policy Representation

The policy π maps states to actions (or action distributions). Two policy types are implemented:

### DQN Policy (Q-Function)

Deep Q-Network learns action-value function Q(s, a):

```
Q(s, a) ≈ Q_θ(s, a)
```

Where Q_θ is a neural network with parameters θ.

**Architecture**:
```
Input: (s, a), with s ∈ ℝ⁷ or ℝ²² and a ∈ [0.5, 1.5]
Hidden: 64 → ReLU → 32 → ReLU
Output: Q(s, a), one value
```

**Greedy Policy** (exploitation): the best of 21 evenly spaced multipliers.
```
π*(s) = argmax_a Q_θ(s, a),  a ∈ {0.50, 0.55, ..., 1.50}
```

**Exploration**: with probability ε, a multiplier drawn uniformly from [0.5, 1.5].
```
ε(t) = ε_end + (ε_start - ε_end) × exp(-t/decay)
```

### PPO Policy (Actor-Critic)

Proximal Policy Optimization learns:
- **Actor**: Policy π_θ(a|s) - probability distribution over actions
- **Critic**: Value function V_φ(s) - expected return from state

**Actor Architecture**:
```
Input: s ∈ ℝ⁷ or ℝ²²
Shared: 64 → ReLU → 64 → ReLU
Actor Head: → 1 (mean μ)
            → 1 (log_std σ)
```

**Action Distribution**:
```
z = μ_θ(s) + σ_θ × ε, ε ~ N(0, 1)
a = 0.5 + sigmoid(z)                       (always inside [0.5, 1.5])
log π_θ(a|s) = log N(z; μ_θ(s), σ_θ²) - log |da/dz|
```

**Critic Architecture**:
```
Input: s ∈ ℝ⁷ or ℝ²²
Shared: 64 → ReLU → 64 → ReLU
Critic Head: → 1 (value V)
```

**Value Function**:
```
V_φ(s) ≈ E[∑_{t'=t}^T γ^(t'-t) r_{t'}]
```

---

## Learning Objective

### DQN Objective

Minimize temporal difference error:

```
L(θ) = E[(r + γ × max_a' Q_θ'(s', a') - Q_θ(s, a))²]
```

Where:
- θ': Target network parameters (periodically updated)
- γ = 0.99: Discount factor
- Experience sampled from replay buffer

**Update Rule**:
```
θ ← θ + α × ∇_θ L(θ)
```

### PPO Objective

Maximize clipped surrogate objective:

**Policy Loss**:
```
L^CLIP(θ) = E[min(r_t(θ) × A_t, clip(r_t(θ), 1-ε, 1+ε) × A_t)]
```

Where:
- r_t(θ) = π_θ(a_t|s_t) / π_θ_old(a_t|s_t): Probability ratio
- A_t: Advantage estimate (GAE)
- ε = 0.2: Clipping parameter

**Value Loss**:
```
L^VF(φ) = E[(V_φ(s_t) - V_target)²]
```

**Entropy Bonus**:
```
L^ENT(θ) = E[H(π_θ(·|s_t))]
```

**Total Loss**:
```
L(θ, φ) = -L^CLIP(θ) + c₁ × L^VF(φ) - c₂ × L^ENT(θ)
```

Where:
- c₁ = 0.5: Value loss coefficient
- c₂ = 0.05: Entropy coefficient

**Advantage Estimation** (Generalized Advantage Estimation):
```
A_t = ∑_{l=0}^∞ (γλ)^l × δ_{t+l}
δ_t = r_t + γ × V(s_{t+1}) - V(s_t)
```

Where λ = 0.95 (GAE parameter).

---

## Implementation Notes

### Episode-Based Learning

**Key Design Choice**: The agent learns across episodes, not within a single episode.

**Rationale**:
- Each episode trains a fresh CNN from scratch
- Prevents overfitting to specific CNN training trajectory
- Agent learns general LR scheduling strategy
- Analogous to meta-learning

**Training Loop**:
```
for episode = 1 to num_episodes:
    Initialize CNN with random weights
    Reset optimizer with base LR
    s = get_initial_state()
    
    for epoch = 1 to max_epochs:
        a = agent.select_action(s)
        s', r = environment.step(a)
        agent.store_transition(s, a, r, s')
        
        if DQN:
            agent.learn()  # Online learning
        
        if early_stopping or epoch == max_epochs:
            break
    
    if PPO and episode % update_freq == 0:
        agent.update_policy()  # Batch learning
```

### Discount Factor

**γ = 0.99**: Standard discount factor for episodic tasks.

**Effective Horizon**:
```
H_eff = 1 / (1 - γ) = 100 steps
```

This horizon is appropriate for:
- Episodes typically 20-100 epochs
- Rewards accumulate over full episode
- Long-term planning encouraged

### Exploration vs Exploitation

**DQN**:
- ε-greedy with uniform random multipliers
- ε decays from 0.9 to 0.05 over 1000 steps
- Balances exploration early, exploitation late

**PPO**:
- Stochastic policy with learned std
- Entropy bonus encourages exploration
- Natural exploration through policy distribution

### State Normalization Impact

Running normalization ensures:
- All state features have comparable scales
- Neural network training stability
- Better generalization across episodes

### Action History Rationale

Including past actions prevents:
- Instant penalization for exploratory actions
- Short-sighted policies
- Ignoring temporal patterns in LR adjustments

---

## Mathematical Summary

**MDP Tuple**: (S, A, P, R, γ)

- **S**: State space (ℝ⁷ or ℝ²²)
- **A**: Action space ([0.5, 1.5])
- **P**: Transition function (deterministic given action, stochastic from CNN training)
- **R**: Reward function (log-based improvement with gap penalty)
- **γ**: Discount factor (0.99)

**Objective**: Find policy π* that maximizes expected cumulative reward:

```
π* = argmax_π E_τ~π [∑_{t=0}^T γ^t × R(s_t, a_t, s_{t+1})]
```

Where τ represents a trajectory (episode) generated by policy π.

---

**Document Status**: Complete  
**Experimental Validation**: see the [project report](https://nawfel-9.github.io/RL-tunes-LR/)
