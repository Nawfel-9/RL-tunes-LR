"""State representation and normalization utilities."""

import torch
import numpy as np
from collections import deque


class ActionHistory:
    """Maintains a sliding window of recent actions."""
    
    def __init__(self, max_len=10):
        self.max_len = max_len
        self.history = deque(maxlen=max_len)
    
    def push(self, action):
        """Add action to history (scalar value, not tensor)."""
        if isinstance(action, torch.Tensor):
            action = action.item()
        self.history.append(action)
    
    def get_features(self, desired_len=10):
        """Get action history features, padded if necessary."""
        if len(self.history) == 0:
            return [1.0] * desired_len  # Default to 1.0 (no change multiplier)
        
        # Pad with the most recent action if history is shorter than desired
        hist_list = list(self.history)
        if len(hist_list) < desired_len:
            hist_list = [hist_list[0]] * (desired_len - len(hist_list)) + hist_list
        
        # Return last desired_len actions
        return hist_list[-desired_len:]
    
    def clear(self):
        self.history.clear()
    
    def __len__(self):
        return len(self.history)


class RunningNormalizer:
    """Maintains running mean and std for online standardization."""
    
    def __init__(self, feature_dim, epsilon=1e-8):
        self.feature_dim = feature_dim
        self.epsilon = epsilon
        self.mean = np.zeros(feature_dim, dtype=np.float32)
        self.var = np.ones(feature_dim, dtype=np.float32)
        self.count = 0
    
    def update(self, batch):
        """Update running statistics with new batch."""
        batch = np.array(batch, dtype=np.float32)
        if batch.ndim == 1:
            batch = batch.reshape(1, -1)
        
        batch_mean = np.mean(batch, axis=0)
        batch_var = np.var(batch, axis=0)
        batch_count = batch.shape[0]
        
        delta = batch_mean - self.mean
        total_count = self.count + batch_count
        
        self.mean = self.mean + delta * batch_count / total_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        M2 = m_a + m_b + delta**2 * self.count * batch_count / total_count
        self.var = M2 / total_count
        self.count = total_count
    
    def normalize(self, x):
        """Normalize input using running statistics."""
        x = np.array(x, dtype=np.float32)
        if self.count == 0:
            return x
        return (x - self.mean) / (np.sqrt(self.var) + self.epsilon)
    
    def reset(self):
        """Reset statistics."""
        self.mean = np.zeros(self.feature_dim, dtype=np.float32)
        self.var = np.ones(self.feature_dim, dtype=np.float32)
        self.count = 0


def build_state_vector(
    epoch, 
    val_loss, 
    val_acc, 
    train_acc, 
    current_lr, 
    val_loss_delta, 
    train_val_gap,
    action_history_5=None,
    action_history_10=None,
    normalize=True,
    normalizer=None,
    num_epochs=50
):
    """
    Build state vector with optional action history.
    
    Args:
        epoch: Current epoch number
        val_loss: Validation loss (raw)
        val_acc: Validation accuracy (percentage)
        train_acc: Training accuracy (percentage)
        current_lr: Current learning rate
        val_loss_delta: Change in validation loss
        train_val_gap: Gap between train and val loss
        action_history_5: Last 5 actions (list)
        action_history_10: Last 10 actions (list)
        normalize: Whether to apply normalization
        normalizer: RunningNormalizer instance
        num_epochs: Total epochs (for epoch normalization)
    
    Returns:
        numpy array of state features
    """
    # Base features (7D)
    base_features = [
        epoch / num_epochs,  # Normalized epoch progress [0, 1]
        val_loss,
        val_acc / 100.0,  # Normalize to [0, 1]
        train_acc / 100.0,
        current_lr,
        val_loss_delta,
        train_val_gap
    ]
    
    # Add action history features
    state_list = base_features.copy()
    
    if action_history_5 is not None:
        state_list.extend(action_history_5)
    
    if action_history_10 is not None:
        state_list.extend(action_history_10)
    
    state = np.array(state_list, dtype=np.float32)
    
    # Apply running normalization if requested
    if normalize and normalizer is not None and normalizer.count > 0:
        state = normalizer.normalize(state)
    
    return state


def normalize_state(state, num_epochs, device=None):
    """
    Legacy function for backward compatibility.
    Simple normalization without action history or running stats.
    """
    state = np.array(state, dtype=np.float32)
    state[0] /= num_epochs  # epoch progression
    state[2] /= 100.0  # validation accuracy percentage -> [0,1]
    state[3] /= 100.0  # smoothed train accuracy
    state[4] /= 0.1  # learning rate relative to 0.1 baseline
    tensor = torch.FloatTensor(state).unsqueeze(0)
    if device is not None:
        tensor = tensor.to(device)
    return tensor
