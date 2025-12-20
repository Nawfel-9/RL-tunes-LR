"""Reward calculation utilities."""

import numpy as np


def calculate_reward_v2(
    val_loss_history,
    train_loss_history,
    lookback=5,
    val_weight=0.8,
    train_weight=0.1,
    gap_weight=0.2,
    gap_tolerance=0.05,
    val_deadband=0.01,
    eps=1e-8
):
    """
    Calculate reward using log-based improvements with deadband and gap tolerance.
    
    Formula:
        val_imp = log(val_loss[t-k] + eps) - log(val_loss[t] + eps)
        train_imp = log(train_loss[t-k] + eps) - log(train_loss[t] + eps)
        gap = val_loss[t] - train_loss[t]
        gap_pen = max(0, gap - gap_tolerance)
        val_imp_adj = max(0, val_imp - val_deadband)  # Apply deadband
        reward = val_weight * val_imp_adj + train_weight * train_imp - gap_weight * gap_pen
    
    Args:
        val_loss_history: List of recent validation losses
        train_loss_history: List of recent training losses
        lookback: How many steps back to compare (k)
        val_weight: Weight for validation improvement (default 0.8)
        train_weight: Weight for training improvement (default 0.1)
        gap_weight: Weight for generalization gap penalty (default 0.2)
        gap_tolerance: Tolerate this much gap before penalizing (g0, default 0.05)
        val_deadband: Deadband for validation improvement (δ, default 0.01)
        eps: Small constant for numerical stability
    
    Returns:
        float: Calculated reward (unclipped)
    """
    if len(val_loss_history) < 2 or len(train_loss_history) < 2:
        return 0.0
    
    # Current values
    current_val = val_loss_history[-1]
    current_train = train_loss_history[-1]
    
    # Previous values (k steps back)
    lookback_idx = max(0, len(val_loss_history) - lookback - 1)
    prev_val = val_loss_history[lookback_idx]
    prev_train = train_loss_history[lookback_idx]
    
    # Log-based improvements
    val_imp = np.log(prev_val + eps) - np.log(current_val + eps)
    train_imp = np.log(prev_train + eps) - np.log(current_train + eps)
    
    # Apply deadband to validation improvement
    val_imp_adj = max(0.0, val_imp - val_deadband)
    
    # Generalization gap penalty (only if exceeds tolerance)
    gap = abs(current_val - current_train)
    gap_pen = max(0.0, gap - gap_tolerance)
    
    # Combined reward
    reward = val_weight * val_imp_adj + train_weight * train_imp - gap_weight * gap_pen
    
    return reward


def calculate_reward_legacy(prev_val_loss, current_val_loss, prev_train_loss, current_train_loss):
    """
    Legacy reward function for backward compatibility.
    
    Args:
        prev_val_loss: Previous validation loss
        current_val_loss: Current validation loss
        prev_train_loss: Previous training loss
        current_train_loss: Current training loss
    
    Returns:
        float: Clipped reward in [-1.0, 1.0]
    """
    val_improve = (prev_val_loss - current_val_loss) / max(prev_val_loss, 1e-9)
    train_improve = (prev_train_loss - current_train_loss) / max(prev_train_loss, 1e-9)
    gap = abs(current_train_loss - current_val_loss)
    reward = 0.6 * val_improve + 0.1 * train_improve - 0.3 * gap
    return np.clip(reward, -1.0, 1.0)
