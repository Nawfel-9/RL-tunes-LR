# RL-tunes-LR: Adaptive Learning Rate Scheduling with Reinforcement Learning

**Version:** 2.0.0  
**Last Updated:** December 20, 2025

A reinforcement learning framework for discovering adaptive learning rate schedules that dynamically adjust during neural network training. The system uses RL agents (DQN and PPO) to learn optimal learning rate adjustments for CNNs trained on CIFAR-10/100 datasets.

---

## Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Usage Examples](#usage-examples)
- [Configuration](#configuration)
- [Documentation](#documentation)
- [Architecture](#architecture)
- [Experimental Results](#experimental-results)
- [Troubleshooting](#troubleshooting)
- [Contributing](#contributing)

---
## Core Documentation

- **[MDP Formulation](docs/MDP.md)**: Markov Decision Process specification
- **[Quick Start Guide](docs/QUICKSTART.md)**: Step-by-step tutorial with examples
- **[Architecture Guide](docs/ARCHITECTURE.md)**: System design and module structure
- **[Implementation Guide](docs/IMPLEMENTATION.md)**: Technical details and troubleshooting

## Overview

RL-tunes-LR addresses the challenge of learning rate scheduling in deep learning by framing it as a reinforcement learning problem. Instead of using fixed schedules (StepLR, CosineAnnealing) or reactive schedules (ReduceLROnPlateau), the system learns to make informed decisions about learning rate adjustments based on training dynamics.

### Problem Statement

Learning rate is one of the most critical hyperparameters in neural network training. Traditional approaches use:
- **Fixed schedules**: Predetermined decay patterns (e.g., step decay, cosine annealing)
- **Reactive schedules**: Adjust based on simple metrics (e.g., validation loss plateaus)

These approaches lack the ability to adapt to complex training dynamics. RL-tunes-LR learns to recognize patterns in training metrics and make intelligent LR adjustments.

### Solution Approach

The system models learning rate scheduling as a Markov Decision Process (MDP):
- **State**: Training metrics (losses, accuracies, learning rate, deltas, action history)
- **Action**: Learning rate multiplier in continuous range [0.5, 1.5]
- **Reward**: Improvement in validation loss with penalties for overfitting
- **Agent**: DQN (off-policy) or PPO (on-policy) learns optimal policy

---

## Key Features

### Reinforcement Learning Agents

**Dual Agent Support**
- **DQN (Deep Q-Network)**: Off-policy learning with experience replay and target networks
- **PPO (Proximal Policy Optimization)**: On-policy learning with clipped surrogate objective and GAE

**Continuous Action Space**
- Smooth learning rate multipliers in range [0.5, 1.5]
- No discrete binning - agents can select any value within range
- Enables fine-grained control over learning rate adjustments

### State Representation

**Base Features (7 dimensions)**
- Current epoch number (normalized)
- Validation loss
- Validation accuracy
- Training accuracy
- Current learning rate
- Validation loss delta (change from previous epoch)
- Generalization gap (train accuracy - val accuracy)

**Enhanced Features (optional, total 22 dimensions)**
- Last 5 actions (short-term memory)
- Last 10 actions (medium-term memory)
- Running normalization (online standardization)

### Reward Function

**Log-Based Reward (v2)**
- Scale-invariant improvements using logarithmic differences
- Deadband filtering to ignore noise (default: 0.01)
- Generalization gap penalty with tolerance (default: 0.05)
- Lookback window for stable estimates (default: 5 epochs)
- Weighted combination: 0.8 × val_improvement + 0.1 × train_improvement - 0.2 × gap_penalty

### Training Features

**Variable-Length Episodes**
- Early stopping based on validation loss patience (default: 20 epochs)
- Saves computation by terminating unproductive episodes
- Maximum epoch limit per episode (configurable)

**Multiple CNN Architectures**
- SimpleCNN: Lightweight 2-layer CNN for fast experiments
- ResNet18: Good accuracy/speed balance (trained from scratch)
- ResNet50: Deep architecture for best accuracy

**Flexible Configuration**
- CIFAR-10 or CIFAR-100 datasets
- Batch size, number of workers, memory pinning
- Early stopping patience
- Agent-specific hyperparameters

---

## Project Structure

```
RL-tunes-LR/
├── agents/                     # RL agent implementations
│   ├── __init__.py
│   ├── dqn_agent.py           # Deep Q-Network agent
│   └── ppo_agent.py           # Proximal Policy Optimization agent
├── models/                     # CNN architectures
│   ├── __init__.py
│   ├── cnn_model.py           # SimpleCNN
│   ├── resnet18_model.py      # ResNet-18 classifier
│   └── resnet50_model.py      # ResNet-50 classifier
├── utils/                      # Utility modules
│   ├── __init__.py
│   ├── data_loader.py         # CIFAR data loading
│   ├── state_utils.py         # State representation & normalization
│   ├── reward_utils.py        # Reward calculation functions
│   ├── training_utils.py      # CNN training helpers
│   └── visualization.py       # Plotting functions
├── docs/                       # Documentation
│   ├── ARCHITECTURE.md        # System architecture details
│   ├── IMPLEMENTATION.md      # Technical implementation guide
│   └── QUICKSTART.md          # Quick start tutorial
├── data/                       # Dataset storage (auto-downloaded)
├── results/                    # Generated plots and metrics
├── main.py                     # CLI entry point
├── training_loops.py           # Main training orchestration
├── test_data.py               # Data loading tests
├── validate.py                # System validation suite
└── README.md                   # This file
```

---

## Installation

### Requirements

- Python 3.8+
- PyTorch 1.12+
- CUDA-capable GPU (optional, recommended for faster training)

### Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/Nawfel-9/RL-tunes-LR.git
   cd RL-tunes-LR
   ```

2. **Create virtual environment** (recommended)
   ```bash
   conda create -n lr_rl python=3.11
   conda activate lr_rl
   ```

3. **Install dependencies**
   ```bash
   pip install torch torchvision numpy matplotlib tqdm
   ```

4. **Verify installation**
   ```bash
   python test_data.py
   python validate.py
   ```

Expected output: Data loads successfully, all validation tests pass.

---

## Quick Start

### Basic Training with PPO

```bash
python main.py --experiment rl --agent ppo --num_episodes 50 --num_epochs 100
```

This command:
- Trains a PPO agent for 50 episodes
- Each episode: CNN trains for up to 100 epochs (with early stopping)
- Uses ResNet18 on CIFAR-10 (defaults)
- Saves plots every 10th episode to `results/`

### Compare with Baselines

```bash
python main.py --experiment all --agent ppo --num_episodes 50 --num_epochs 100
```

This runs:
1. StepLR baseline (1 run)
2. CosineAnnealing baseline (1 run)
3. ReduceLROnPlateau baseline (1 run)
4. PPO agent (50 episodes)

All experiments use the same CNN architecture and dataset for fair comparison.

### Performance Optimization

```bash
python main.py \
  --experiment rl \
  --agent ppo \
  --num_episodes 50 \
  --num_epochs 100 \
  --batch_size 128 \
  --num_workers 6 \
  --pin_memory \
  --prefetch_factor 4
```

Performance tips:
- Set `--num_workers` to your CPU core count
- Enable `--pin_memory` if you have a GPU
- Increase `--batch_size` if you have sufficient GPU memory

---

## Usage Examples

### Train DQN Agent

```bash
python main.py --experiment rl --agent dqn --num_episodes 50 --num_epochs 100
```

DQN uses off-policy learning with experience replay. Good for initial experiments.

### Use ResNet50 on CIFAR-100

```bash
python main.py \
  --experiment rl \
  --agent ppo \
  --model resnet50 \
  --dataset cifar100 \
  --num_episodes 50 \
  --num_epochs 100 \
  --batch_size 64
```

Note: ResNet50 requires more GPU memory. Reduce batch size if needed.

### Minimal State Representation

```bash
python main.py \
  --experiment rl \
  --agent ppo \
  --no_action_history \
  --num_episodes 50 \
  --num_epochs 100
```

Disables action history (7D state instead of 22D). Faster training, may reduce performance.

### Aggressive Early Stopping

```bash
python main.py \
  --experiment rl \
  --agent ppo \
  --early_stopping_patience 15 \
  --num_episodes 100 \
  --num_epochs 100
```

Stops episodes after 15 epochs without improvement. Saves time on unproductive episodes.

### Run Single Baseline

```bash
python main.py --experiment steplr --num_episodes 1 --num_epochs 100
```

Available baselines: `steplr`, `cosine`, `plateau`

---

## Configuration

### Command-Line Arguments

**Required Arguments**
- `--experiment`: Experiment type
  - `rl`: Train RL agent
  - `steplr`: StepLR baseline
  - `cosine`: CosineAnnealing baseline
  - `plateau`: ReduceLROnPlateau baseline
  - `all`: Run all baselines + RL

**RL Agent Configuration**
- `--agent`: Agent type (`dqn` or `ppo`, default: `dqn`)
- `--num_episodes`: Number of training episodes (default: 50)
- `--early_stopping_patience`: Early stopping patience in epochs (default: 20)
- `--ppo_update_freq`: PPO policy update frequency in episodes (default: 4)
- `--no_action_history`: Disable action history (7D state)
- `--accuracy_target`: End a run once validation accuracy (%) reaches this value (default: off). Leave it off for comparisons
- `--use_old_reward`: Use legacy reward function

**Model & Data Configuration**
- `--model`: CNN architecture (`simple_cnn`, `resnet18`, `resnet50`, default: `resnet18`)
- `--dataset`: Dataset (`cifar10` or `cifar100`, default: `cifar10`)
- `--num_epochs`: Maximum epochs per episode (default: 100)
- `--batch_size`: Batch size for training (default: 128)

**Performance Configuration**
- `--num_workers`: DataLoader worker processes (default: 4)
- `--pin_memory`: Enable pinned memory for GPU
- `--prefetch_factor`: Batches prefetched per worker (default: 2)

### Hyperparameter Defaults

**PPO Agent**
- Learning rate: 5e-4
- Discount factor (gamma): 0.99
- GAE lambda: 0.95
- Clip epsilon: 0.2
- Entropy coefficient: 0.05
- Value loss coefficient: 0.5
- PPO epochs per update: 10
- Mini-batch size: 64

**DQN Agent**
- Learning rate: 1e-4
- Discount factor (gamma): 0.99
- Epsilon start: 0.9
- Epsilon end: 0.05
- Epsilon decay: 1000 steps
- Replay buffer size: 10,000
- Batch size: 128

---

## Files

- **agents/**: RL agent implementations
  - `dqn_agent.py`: DQN with experience replay and target networks
  - `ppo_agent.py`: PPO with actor-critic architecture and GAE

- **models/**: CNN architectures for CIFAR classification
  - `cnn_model.py`: Simple 2-layer CNN
  - `resnet18_model.py`: ResNet-18, randomly initialized
  - `resnet50_model.py`: ResNet-50, randomly initialized

- **utils/**: Utility functions and classes
  - `data_loader.py`: CIFAR-10/100 data loading with train/val split
  - `state_utils.py`: State representation, action history, normalization
  - `reward_utils.py`: Reward calculation functions (v2 and legacy)
  - `training_utils.py`: CNN training, evaluation, and weight reset
  - `visualization.py`: Metric plotting and visualization

---

## Architecture

### System Overview

```
┌─────────────────┐
│   main.py       │  CLI entry point
└────────┬────────┘
         │
         v
┌─────────────────┐
│ training_loops  │  Training orchestration
└────────┬────────┘
         │
    ┌────┴────┐
    v         v
┌───────┐  ┌──────┐
│ Agent │  │ CNN  │  RL agent controls CNN learning rate
└───┬───┘  └──┬───┘
    │         │
    └────┬────┘
         v
    ┌────────┐
    │ Utils  │  State, reward, data, plotting
    └────────┘
```

### Training Flow

1. **Initialization**
   - Load CIFAR data
   - Create RL agent (DQN or PPO)
   - Initialize state normalizer

2. **Episode Loop** (repeated for num_episodes)
   - Reset CNN weights
   - Reset optimizer with base learning rate
   - Initialize action history
   
   3. **Epoch Loop** (up to num_epochs per episode)
      - Agent observes current state
      - Agent selects learning rate multiplier
      - CNN trains for one epoch
      - Compute reward from training metrics
      - Update state representation
      - Agent learns from experience
      - Check early stopping condition
   
   4. **Episode End**
      - Update PPO policy (if using PPO and batch ready)
      - Update DQN target network (if using DQN)
      - Save plots (every 10th episode)
      - Print episode summary

3. **Experiment End**
   - Final plots and metrics saved to `results/`

### Key Design Decisions

**Unified Training Loop**
- Single `run_experiment()` function handles both RL and baseline modes
- Baselines run once (deterministic)
- RL agents run multiple episodes (learning)

**Episode-Based Learning**
- Each episode: fresh CNN, full training from scratch
- Agent learns across episodes, not within single episode
- Prevents overfitting to specific CNN trajectory

**State Normalization**
- Running normalization using Welford's algorithm
- Prevents scale issues across different metrics
- Improves neural network stability

**Continuous Action Space**
- No discrete LR bins - smooth multipliers
- Enables fine-grained control
- Better exploration of LR landscape

---

## Experimental Results

**Note**: Experiments have not been run yet. This section will be updated with:
- Performance comparisons (PPO vs DQN vs Baselines)
- Final validation accuracies
- Learning curves
- Optimal hyperparameter settings
- Training time comparisons

To generate results, run the comparison experiment:
```bash
python main.py --experiment all --agent ppo --num_episodes 50 --num_epochs 100
```

---

## Troubleshooting

### Common Issues

**OpenMP Conflict Warning**
```
OMP: Error #15: Initializing libiomp5md.dll...
```
**Fix**: Already handled in code. If issue persists, ensure plotly/streamlit are uninstalled.

**CUDA Out of Memory**
```
RuntimeError: CUDA out of memory
```
**Fix**: Reduce `--batch_size` (try 64 or 32)

**Slow Training**
- Enable `--pin_memory` if using GPU
- Set `--num_workers` to CPU core count
- Increase `--prefetch_factor` to 4

**Early Stopping Too Aggressive**
- Increase `--early_stopping_patience` (default: 20)
- Agent may need more epochs to explore

**Agent Not Learning**
- Verify validation accuracy improves across episodes
- Check plots in `results/` for trends
- Try different agent (`--agent ppo` vs `--agent dqn`)
- Increase `--num_episodes` for more learning time

### Validation

Run the validation suite to check system health:
```bash
python validate.py
```

This tests:
- Module imports
- Action history functionality
- State normalization
- Reward calculations
- Agent initialization
- Model forward passes

---

## Contributing

Areas for improvement:

**Algorithm Extensions**
- Additional RL algorithms (A3C, SAC, TD3)
- Curriculum learning for episodes
- Transfer learning across datasets

**Feature Enhancements**
- Multi-agent ensemble learning
- Automatic hyperparameter tuning
- Integration with experiment tracking (W&B, TensorBoard)

**Evaluation**
- More comprehensive baselines
- Statistical significance testing
- Ablation studies

**Code Quality**
- Unit tests for all modules
- Integration tests
- Performance profiling

---

## Contact

For questions or issues:
- Email: Nawfel.elkhamkhoumi2004@gmail.com

---

**Version History**
- v2.0.0 (December 2025): Major refactoring with unified training loop, PPO agent, continuous actions, enhanced state representation
- v1.0.0 (Initial release): Basic DQN implementation with discrete actions
