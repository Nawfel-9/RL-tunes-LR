"""
Utility modules for RL-tunes-LR.

This package contains:
- data_loader: CIFAR-10/100 data loading
- state_utils: State representation and normalization
- reward_utils: Reward calculation functions
- training_utils: CNN training/evaluation helpers
- visualization: Plotting utilities
"""

from .data_loader import get_cifar_loaders
from .state_utils import (
    ActionHistory,
    RunningNormalizer,
    build_state_vector,
    normalize_state
)
from .reward_utils import (
    calculate_reward_v2,
    calculate_reward_legacy
)
from .training_utils import (
    train_epoch,
    evaluate_epoch,
    set_learning_rate,
    reset_weights
)
from .visualization import save_metric_plot

__all__ = [
    # Data loading
    'get_cifar_loaders',
    
    # State utilities
    'ActionHistory',
    'RunningNormalizer',
    'build_state_vector',
    'normalize_state',
    
    # Reward utilities
    'calculate_reward_v2',
    'calculate_reward_legacy',
    
    # Training utilities
    'train_epoch',
    'evaluate_epoch',
    'set_learning_rate',
    'reset_weights',
    
    # Visualization
    'save_metric_plot',
]
