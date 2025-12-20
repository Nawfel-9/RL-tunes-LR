# Project Architecture: RL-tunes-LR v2.0

## Overview

This document describes the clean, modular architecture of RL-tunes-LR after refactoring. The codebase is organized into logical modules with clear separation of concerns.

---

## Directory Structure

```
RL-tunes-LR/
├── agents/                     # RL agent implementations
│   ├── __init__.py            # Agent package exports
│   ├── dqn_agent.py           # Deep Q-Network agent (off-policy)
│   └── ppo_agent.py           # Proximal Policy Optimization (on-policy)
│
├── models/                     # CNN architectures
│   ├── __init__.py            # Model package exports + build_model()
│   ├── cnn_model.py           # SimpleCNN (2-layer lightweight)
│   ├── resnet18_model.py      # ResNet-18 classifier
│   └── resnet50_model.py      # ResNet-50 classifier
│
├── utils/                      # Utility modules
│   ├── __init__.py            # Utils package exports
│   ├── data_loader.py         # CIFAR-10/100 data loading
│   ├── state_utils.py         # State representation & normalization
│   ├── reward_utils.py        # Reward calculation functions
│   ├── training_utils.py      # CNN training/evaluation helpers
│   └── visualization.py       # Plotting and metrics visualization
│
├── training_loops.py           # Main training orchestration
├── main.py                     # CLI entry point
├── test_data.py               # Data loading tests
├── validate.py                # Full system validation suite
│
├── results/                    # Generated plots and outputs
│
└── [Documentation files]
    ├── README.md
    ├── QUICKSTART.md
    ├── IMPLEMENTATION.md
    ├── CHANGES.md
    └── ARCHITECTURE.md (this file)
```

---

## Module Responsibilities

### 1. `agents/` - RL Agent Implementations

**Purpose**: Contains reinforcement learning agents that control learning rates.

#### `dqn_agent.py` (Deep Q-Network)
- **Classes**:
  - `QNetwork`: Q-value function approximator (64→32 MLP)
  - `ReplayBuffer`: Experience replay storage (10k capacity)
  - `RLAgent`: Main DQN agent class
- **Key Features**:
  - Off-policy learning
  - Epsilon-greedy exploration with decay
  - Target network for stability
  - Continuous action adaptation

#### `ppo_agent.py` (Proximal Policy Optimization)
- **Classes**:
  - `ActorCritic`: Shared backbone with actor/critic heads
  - `RolloutBuffer`: On-policy trajectory storage
  - `PPOAgent`: Main PPO agent class
- **Key Features**:
  - On-policy learning
  - Gaussian policy with learned std
  - GAE for advantage estimation
  - Clipped surrogate objective

**Usage Example**:
```python
from agents import RLAgent, PPOAgent

# DQN agent
dqn = RLAgent(state_dim=22, action_dim=1, continuous=True)
action = dqn.act(state)

# PPO agent
ppo = PPOAgent(state_dim=22, action_dim=1)
action, log_prob, value = ppo.act(state)
```

---

### 2. `models/` - CNN Architectures

**Purpose**: Contains CNN models for CIFAR-10/100 classification.

#### `cnn_model.py` (SimpleCNN)
- 2-layer CNN: Conv(32)→Conv(64)→FC(256)→FC(classes)
- BatchNorm + Dropout(0.3)
- Fast training, baseline performance

#### `resnet18_model.py` (ResNet18)
- Pretrained ResNet-18 backbone
- Custom classification head
- Good balance speed/accuracy

#### `resnet50_model.py` (ResNet50)
- Pretrained ResNet-50 backbone
- Higher capacity, slower training
- Best accuracy potential

#### `__init__.py` - Factory Function
- `build_model(model_name, num_classes)`: Creates model instances
- Centralizes model creation logic
- Easy to extend with new architectures

**Usage Example**:
```python
from models import build_model

model = build_model('resnet18', num_classes=10)
```

---

### 3. `utils/` - Utility Modules

**Purpose**: Reusable components shared across the codebase.

#### `data_loader.py`
- **Function**: `get_cifar_loaders()`
- Loads CIFAR-10 or CIFAR-100
- 80/20 train/val split
- Configurable batch size, workers, prefetching

#### `state_utils.py`
- **Classes**:
  - `ActionHistory`: Sliding window of recent actions (5/10 steps)
  - `RunningNormalizer`: Online standardization (Welford's algorithm)
- **Functions**:
  - `build_state_vector()`: Constructs state with optional action history
  - `normalize_state()`: Legacy normalization (backward compatibility)

#### `reward_utils.py`
- **Functions**:
  - `calculate_reward_v2()`: New log-based reward with deadband
  - `calculate_reward_legacy()`: Original reward function

#### `training_utils.py`
- **Functions**:
  - `train_epoch()`: Train CNN for one epoch
  - `evaluate_epoch()`: Evaluate on validation set
  - `set_learning_rate()`: Manually set optimizer LR
  - `reset_weights()`: Reinitialize model parameters

#### `visualization.py`
- **Function**: `save_metric_plot()`
- Creates line plots for training metrics
- Saves to `results/` directory
- Grid, legend, labels

**Usage Example**:
```python
from utils import (
    get_cifar_loaders,
    ActionHistory,
    calculate_reward_v2,
    train_epoch
)

# Load data
train_loader, val_loader = get_cifar_loaders(batch_size=128)

# Track actions
history = ActionHistory(max_len=10)
history.push(1.2)

# Calculate reward
reward = calculate_reward_v2(val_losses, train_losses)

# Train
loss, acc = train_epoch(model, train_loader, optimizer, criterion, device)
```

---

### 4. `training_loops.py` - Training Orchestration

**Purpose**: High-level training logic that coordinates agents, models, and utilities.

#### Main Functions

##### `run_rl_experiment()`
- Unified training loop for both DQN and PPO
- Handles:
  - Episode management
  - State building & normalization
  - Action selection & execution
  - Reward calculation
  - Agent updates (PPO batch / DQN online)
  - Early stopping
  - Metrics logging & plotting

##### `run_baseline_experiment()`
- Standard training with fixed schedulers
- Supports: StepLR, CosineAnnealingLR, ReduceLROnPlateau
- Same evaluation metrics as RL experiments

**Design Principles**:
- **Minimal duplication**: Shared logic extracted to utils
- **Clean control flow**: Each step clearly commented
- **Configurable**: All hyperparameters parameterized
- **Readable**: Enhanced logging and progress bars

---

### 5. `main.py` - CLI Entry Point

**Purpose**: Command-line interface for running experiments.

**Responsibilities**:
- Parse command-line arguments
- Load data via `get_cifar_loaders()`
- Dispatch to appropriate training function
- Handle experiment types: `rl`, `steplr`, `cosine`, `plateau`, `all`

**Design**: Thin wrapper around training logic (minimal business logic).

---

### 6. Test & Validation Scripts

#### `test_data.py`
- Unit test for data loading
- Verifies batch shapes
- Quick sanity check

#### `validate.py`
- Comprehensive validation suite
- Tests all major components:
  - Imports
  - ActionHistory
  - RunningNormalizer
  - Reward functions
  - State building
  - Agent initialization
  - Model forward passes

**Usage**: Run `python validate.py` before experiments.

---

## Design Principles

### 1. **Separation of Concerns**
- Agents: RL algorithms
- Models: CNN architectures
- Utils: Reusable components
- Training: Orchestration logic
- Main: CLI interface

### 2. **Single Responsibility**
Each module has one clear purpose:
- `data_loader.py`: Only data loading
- `reward_utils.py`: Only reward calculation
- `training_utils.py`: Only CNN training helpers

### 3. **DRY (Don't Repeat Yourself)**
- Common logic extracted to utils
- `build_model()` centralizes model creation
- `train_epoch()` / `evaluate_epoch()` reused everywhere

### 4. **Open/Closed Principle**
- Easy to add new agents (extend `agents/`)
- Easy to add new models (extend `models/`)
- Easy to add new reward functions (extend `reward_utils.py`)

### 5. **Minimal Coupling**
- Modules depend on interfaces, not implementations
- Clear import boundaries
- No circular dependencies

### 6. **Testability**
- Small, focused functions
- Pure functions where possible (reward calculation)
- Validation suite covers all components

---

## Import Graph

```
main.py
  ↓
  ├─→ utils (data_loader)
  └─→ training_loops
       ↓
       ├─→ agents (RLAgent, PPOAgent)
       ├─→ models (build_model)
       └─→ utils (all utility modules)

test_data.py
  ↓
  └─→ utils (data_loader)

validate.py
  ↓
  ├─→ agents
  ├─→ models
  └─→ utils
```

**No circular dependencies**: Clean directed acyclic graph.

---

## Adding New Components

### Adding a New Agent
1. Create `agents/new_agent.py`
2. Implement agent class with `act()`, `observe()`, `update()` methods
3. Export in `agents/__init__.py`
4. Add agent type to `training_loops.py` (agent selection logic)

### Adding a New Model
1. Create `models/new_model.py`
2. Implement PyTorch `nn.Module`
3. Update `build_model()` in `models/__init__.py`
4. Add choice to `main.py` argument parser

### Adding a New Utility
1. Create appropriate file in `utils/`
2. Implement pure functions or reusable classes
3. Export in `utils/__init__.py`
4. Import where needed (no global state)

---

## File Size Guidelines

| File | Lines | Status |
|------|-------|--------|
| `agents/dqn_agent.py` | ~100 | Reasonable |
| `agents/ppo_agent.py` | ~350 | Acceptable (complex algorithm) |
| `models/*.py` | ~30-50 | Good |
| `utils/*.py` | ~50-150 | Good |
| `training_loops.py` | ~400 | Acceptable (main logic) |
| `main.py` | ~80 | Good |

**Goal**: Most files under 200 lines, complex algorithms can be 300-400 lines.

---

## Maintenance Guidelines

### When to Extract Code
- Function is used in 2+ places → Extract to utils
- Logic is >50 lines → Consider splitting
- Module >500 lines → Split into submodules

### When to Keep Code Inline
- Used only once and <20 lines
- Highly specific to one context
- Extracting would hurt readability

### Code Review Checklist
- [ ] No duplicate code across files
- [ ] Clear module boundaries
- [ ] Imports are organized
- [ ] Functions have docstrings
- [ ] No unused imports
- [ ] No dead code

---

## Migration from Old Structure

### Old → New Mapping

| Old File | New Location |
|----------|--------------|
| `utils.py` (monolithic) | `utils/` (5 modules) |
| `rl_agent.py` | `agents/dqn_agent.py` |
| `ppo_agent.py` | `agents/ppo_agent.py` |
| `cnn_model.py` | `models/cnn_model.py` |
| `resnet*.py` | `models/resnet*.py` |

### Deleted Code
- `ExponentialMovingAverage` class (unused)
- Duplicate helper functions
- Inline plotting code

### Refactored Code
- `build_model()`: training_loops → models/__init__
- `train_epoch()`, `evaluate_epoch()`: training_loops → training_utils
- `save_metric_plot()`: training_loops → visualization
- Data loading: utils.py → data_loader.py
- State utilities: utils.py → state_utils.py
- Reward functions: utils.py → reward_utils.py

---

## Performance Considerations

### Import Time
- **Lazy imports**: Heavy modules (torch, matplotlib) only imported where used
- **Package structure**: Clear dependencies prevent circular imports

### Code Organization
- **Hot paths**: Critical training code in `training_utils.py` (compiled well)
- **Cold paths**: Plotting in separate module (doesn't slow training)

### Memory
- **No global state**: All state passed explicitly
- **Clear ownership**: Each component owns its data

---

## Future Improvements

### Potential Enhancements
1. **Config files**: YAML/JSON for hyperparameters instead of CLI args
2. **Logging**: Proper logger instead of print statements
3. **Checkpointing**: Save/load full experiment state
4. **Parallel training**: Multi-GPU / distributed support
5. **Experiment tracking**: Integration with Weights & Biases / TensorBoard

### Structural Changes (if needed)
- Split `training_loops.py` into `rl_training.py` + `baseline_training.py` if it grows
- Add `config/` directory for experiment configs
- Add `experiments/` for saved results and analysis scripts

---

## Summary

The refactored architecture achieves:

✅ **Modularity**: Clear module boundaries, easy to understand and extend  
✅ **Maintainability**: DRY principle, single responsibility, no dead code  
✅ **Testability**: Small functions, validation suite, clear interfaces  
✅ **Scalability**: Easy to add agents, models, utilities  
✅ **Readability**: Logical organization, consistent structure, good documentation

**Key Insight**: Keep it simple. Don't over-engineer. Extract when it helps, inline when it's clearer.

---

**Last Updated**: December 20, 2025  
**Version**: 2.0.0 (Post-Refactoring)
