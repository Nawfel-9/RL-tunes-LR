# RL-tunes-LR: Comprehensive Refactoring Documentation

## Overview

This document describes the major refactoring of the RL-tunes-LR project, which now supports both **DQN** and **PPO** agents with significantly enhanced features for adaptive learning rate scheduling.

---

## Key Changes Summary

### 1. **New PPO Agent** (`ppo_agent.py`)
- **Actor-Critic Architecture**: Shared backbone with separate actor and critic heads
- **Continuous Action Space**: Outputs LR multipliers in range [0.5, 1.5]
- **Learned Standard Deviation**: Policy adaptively controls exploration
- **GAE (Generalized Advantage Estimation)**: λ=0.95 for bias-variance tradeoff
- **Clipped Surrogate Objective**: ε_clip=0.2 for stable policy updates
- **Entropy Bonus**: Coefficient=0.01 to encourage exploration
- **Rollout Buffer**: On-policy learning with 4-episode batches

### 2. **Enhanced State Representation** (`utils.py`)
- **Action History Tracking**: 
  - Last 5 actions (short-term memory)
  - Last 10 actions (medium-term memory)
  - Prevents instant penalization for slight performance drops
- **Running Standardization**: 
  - Online normalization of state features
  - Maintains running mean/std for each dimension
  - Improves neural network stability
- **Configurable State Dimension**:
  - Base: 7D (epoch, val_loss, val_acc, train_acc, lr, val_delta, gap)
  - With history: 22D (7 + 5 + 10)

### 3. **New Reward Function** (`utils.calculate_reward_v2`)
Logarithmic-based improvements with deadband and gap tolerance:

```python
val_imp = log(val_loss[t-k] + eps) - log(val_loss[t] + eps)
train_imp = log(train_loss[t-k] + eps) - log(train_loss[t] + eps)
gap = val_loss[t] - train_loss[t]
gap_pen = max(0, gap - g0)  # Tolerate small gaps (g0=0.05)
val_imp_adj = max(0, val_imp - δ)  # Deadband (δ=0.01)
reward = 0.8 * val_imp_adj + 0.1 * train_imp - 0.2 * gap_pen
```

**Benefits**:
- Scale-invariant (percentual improvements)
- Deadband reduces noise from minor fluctuations
- Gap tolerance prevents overfitting penalties
- Unclipped rewards for better value estimation

### 4. **Continuous Action Space** (Both Agents)
- **DQN**: Learns Q(s, a) with the multiplier as an input, picks the best of 21 candidates, explores uniformly
- **PPO**: Native continuous actions with a learned Gaussian squashed into the valid range
- **Range**: [0.5, 1.5] (LR multipliers)
- **No Hard LR Clipping**: Removed per user request (only prevents numerical underflow at 1e-8)

### 5. **Variable-Length Episodes**
- **Early Stopping**: Episodes terminate if no validation improvement for N epochs (default: 10)
- **Terminal States**: Last epoch marked as `done=True` for proper value bootstrapping
- **Efficiency**: Reduces wasted computation on converged runs

### 6. **Optimizer Reset**
- CNN weights AND optimizer state reset at start of each episode
- Ensures independent episodes without momentum carryover

### 7. **Enhanced Logging**
- **Progress Bar**: Real-time metrics (lr, action, losses, reward, exploration)
- **Episode Summary**: Final accuracy, best loss, reward stats, LR range
- **Agent-Specific Metrics**:
  - DQN: Epsilon value
  - PPO: Policy std, entropy
- **Additional Plots**: Learning rate schedule visualization

### 8. **Unified Training Loop** (`run_experiment`)
Single function supporting both DQN and PPO with:
- Agent selection via `agent_type` parameter
- Configurable action history
- Switchable reward functions (new/legacy)
- PPO batch updates (every 4 episodes)
- DQN target network updates (every episode)

---

## File Structure

```
RL-tunes-LR/
├── main.py                 # CLI entry point with --agent flag
├── ppo_agent.py            # NEW: PPO implementation
├── rl_agent.py             # UPDATED: DQN with continuous actions
├── training_loops.py       # REFACTORED: Unified RL training loop
├── utils.py                # ENHANCED: State/reward utilities
├── cnn_model.py            # Unchanged
├── resnet18_model.py       # Unchanged
├── resnet50_model.py       # Unchanged
├── test_data.py            # Unchanged
├── planning.md             # Original design doc
├── README.md               # User guide
└── IMPLEMENTATION.md       # This file
```

---

## Usage Examples

### Basic PPO Training
```bash
python main.py --experiment rl --agent ppo --num_episodes 50 --num_epochs 50
```

### DQN with Old Reward (Compatibility Test)
```bash
python main.py --experiment rl --agent dqn --use_old_reward --num_episodes 50
```

### PPO without Action History (Reduced State)
```bash
python main.py --experiment rl --agent ppo --no_action_history --num_episodes 50
```

### Full Comparison Suite
```bash
python main.py --experiment all --agent ppo --num_episodes 50
```

### Custom Configuration
```bash
python main.py \
  --experiment rl \
  --agent ppo \
  --model resnet18 \
  --dataset cifar100 \
  --num_episodes 100 \
  --num_epochs 50 \
  --early_stopping_patience 15 \
  --ppo_update_freq 4 \
  --batch_size 128
```

---

## Hyperparameters

### PPO Agent
| Parameter | Default | Description |
|-----------|---------|-------------|
| `state_dim` | 22 | Input dimension (7 base + 5 + 10 history) |
| `action_dim` | 1 | Output dimension (LR multiplier) |
| `hidden_dim` | 64 | Neurons in hidden layers |
| `lr` | 3e-4 | Adam learning rate |
| `gamma` | 0.99 | Discount factor |
| `gae_lambda` | 0.95 | GAE lambda |
| `clip_epsilon` | 0.2 | PPO clip range |
| `value_coef` | 0.5 | Value loss coefficient |
| `entropy_coef` | 0.01 | Entropy bonus coefficient |
| `max_grad_norm` | 0.5 | Gradient clipping threshold |
| `ppo_epochs` | 10 | Optimization epochs per update |
| `batch_size` | 64 | Mini-batch size |

### DQN Agent
| Parameter | Default | Description |
|-----------|---------|-------------|
| `state_dim` | 22 | Input dimension |
| `action_dim` | 1 | Output dimension |
| `replay_capacity` | 10000 | Replay buffer size |
| `batch_size` | 128 | Sampling batch size |
| `gamma` | 0.99 | Discount factor |
| `eps_start` | 0.9 | Initial exploration |
| `eps_end` | 0.05 | Final exploration |
| `eps_decay` | 1000 | Decay rate (steps) |
| `lr` | 1e-4 | Adam learning rate |

### Reward Function V2
| Parameter | Default | Description |
|-----------|---------|-------------|
| `lookback` | 5 | Steps back for comparison |
| `val_weight` | 0.8 | Validation improvement weight |
| `train_weight` | 0.1 | Training improvement weight |
| `gap_weight` | 0.2 | Overfitting penalty weight |
| `gap_tolerance` | 0.05 | Tolerable train-val gap |
| `val_deadband` | 0.01 | Minimum val improvement to reward |

---

## Technical Details

### State Vector Composition

**Base Features (7D)**:
1. `epoch / num_epochs` - Training progress [0, 1]
2. `val_loss` - Validation loss (raw)
3. `val_acc / 100` - Validation accuracy [0, 1]
4. `train_acc / 100` - Training accuracy [0, 1]
5. `current_lr` - Current learning rate
6. `val_loss_delta` - Change in validation loss
7. `train_val_gap` - Train loss - Val loss

**Action History (15D)**:
8-12. Last 5 LR multipliers
13-22. Last 10 LR multipliers

**Normalization**:
- Running standardization: (x - μ) / (σ + ε)
- Updated online after each epoch

### Action Space

**Continuous**: μ ∈ [0.5, 1.5]
- μ < 1.0: Decrease LR
- μ = 1.0: Maintain LR
- μ > 1.0: Increase LR

**Applied**: `new_lr = current_lr × μ`

**No hard clipping** (user requirement) except numerical underflow protection at 1e-8.

### PPO Update Schedule

1. Collect 4 episodes (≈200 steps)
2. Compute GAE advantages
3. Update policy for 10 epochs
4. Clear rollout buffer
5. Repeat

### DQN Update Schedule

1. Store (s, a, r, s') in replay buffer
2. Sample batch of 128 transitions
3. Compute TD targets using target network
4. Update policy network
5. Update target network every episode

---

## Comparison: DQN vs PPO

| Aspect | DQN | PPO |
|--------|-----|-----|
| **Learning** | Off-policy | On-policy |
| **Buffer** | Replay (10k) | Rollout (4 episodes) |
| **Exploration** | ε-greedy, uniform | Learned Gaussian std |
| **Action Space** | Adapted continuous | Native continuous |
| **Sample Efficiency** | High (reuses data) | Moderate (on-policy) |
| **Stability** | Moderate (replay helps) | High (trust region) |
| **Convergence** | Slower (target net lag) | Faster (on-policy) |
| **Best For** | Long-horizon tasks | Short-horizon tasks |

---

## Backward Compatibility

### Legacy Support
- Old discrete action DQN: Set `continuous=False` in RLAgent
- Old reward function: Use `--use_old_reward` flag
- Simple state (7D): Use `--no_action_history` flag
- Legacy `normalize_state()` function preserved

### Migration Path
1. **Test with old reward**: Compare DQN performance with `--use_old_reward`
2. **Test without history**: Verify 7D state works with `--no_action_history`
3. **Full PPO**: Enable all features for optimal performance

---

## Debugging & Diagnostics

### Check State Dimension
```python
# In run_experiment, printed at start:
# "State Dim: 22" (with history) or "State Dim: 7" (without)
```

### Monitor Exploration
- **DQN**: Watch `eps` in progress bar (should decay 0.9 → 0.05)
- **PPO**: Watch `std` in progress bar (starts near 0.6, measured before squashing)

### Validate Rewards
- New reward should be in range [-2, +2] (unbounded)
- Old reward was clipped to [-1, +1]
- Check `reward` in progress bar each epoch

### Track Learning Rate
- Plot saved as `{episode_tag}_lr.png`
- Should vary smoothly (action history smooths transitions)
- Range logged in episode summary

---

## Performance Tips

### For PPO
1. **Increase entropy coef** (0.01 → 0.02) if policy converges too fast
2. **Decrease PPO epochs** (10 → 5) if overfitting to rollout
3. **Increase update frequency** (4 → 8 episodes) for more stable updates

### For DQN
1. **Increase replay capacity** (10k → 50k) for more diverse experience
2. **Decrease eps_decay** (1000 → 500) for faster exploitation
3. **Update target net more often** (every episode → every 3 episodes)

### General
1. Use `--early_stopping_patience 5` for faster experimentation
2. Use `--num_workers 0` if encountering multiprocessing issues
3. Monitor GPU memory with `nvidia-smi` (ResNet50 uses ~3GB)

---

## Known Issues & Limitations

1. **DQN Continuous Actions**: Adapted from discrete, may not be as stable as native continuous
2. **No LR Clipping**: Can lead to numerical issues if actions are extreme (mitigated by clamping)
3. **PPO On-Policy**: Requires more episodes for same sample count as DQN
4. **Action History**: Increases state dim → slower agent updates (acceptable tradeoff)

---

## Future Enhancements

1. **Recurrent Policies**: LSTM/GRU instead of action history
2. **Multi-Task Learning**: Train on multiple datasets simultaneously
3. **Hyperparameter Optimization**: Auto-tune PPO coefficients
4. **Distributed Training**: Parallel episode collection (A3C style)
5. **Curriculum Learning**: Progressive difficulty in CNN training

---
