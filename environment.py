"""What the agent sees and what it is rewarded for."""
from collections import deque

import numpy as np

STATE_SIZE = 7 + 5 + 10


class RunningNormalizer:
    """Brings each value of the state to a mean of 0 and a spread of 1, as the values arrive."""

    def __init__(self, size=STATE_SIZE):
        self.mean = np.zeros(size, dtype=np.float32)
        self.var = np.ones(size, dtype=np.float32)
        self.count = 0

    def update(self, values):
        delta = values - self.mean
        total = self.count + 1
        self.mean = self.mean + delta / total
        self.var = (self.var * self.count + delta**2 * self.count / total) / total
        self.count = total

    def normalize(self, values):
        return (values - self.mean) / (np.sqrt(self.var) + 1e-8)


class Observer:
    """Follows one training run: its losses, its learning rate and the last choices of the agent."""

    def __init__(self, num_epochs, val_loss, val_acc):
        self.num_epochs = num_epochs
        self.actions = deque([1.0] * 10, maxlen=10)
        # Before the first epoch, the training values are not known: the validation ones replace them.
        self.val_losses, self.train_losses = [val_loss], [val_loss]
        self.val_acc = self.train_acc = val_acc

    def add_epoch(self, train_loss, train_acc, val_loss, val_acc):
        self.train_losses.append(train_loss)
        self.val_losses.append(val_loss)
        self.train_acc, self.val_acc = train_acc, val_acc

    def state(self, learning_rate):
        losses, epoch = self.val_losses, len(self.val_losses) - 1
        actions = list(self.actions)
        return np.array([
            epoch / self.num_epochs,
            losses[-1],
            self.val_acc / 100,
            self.train_acc / 100,
            learning_rate,
            losses[-2] - losses[-1] if epoch else 0.0,
            self.train_losses[-1] - losses[-1],
            *actions[-5:],
            *actions,
        ], dtype=np.float32)

    def reward(self):
        """
        Progress of the losses over the last 5 epochs, minus a penalty for overfitting.

        The logarithm makes the same relative progress worth the same at the start and at the end.
        """
        before = max(0, len(self.val_losses) - 6)
        progress = lambda losses: np.log(losses[before] + 1e-8) - np.log(losses[-1] + 1e-8)
        val_progress = max(0.0, progress(self.val_losses) - 0.01)  # ignore very small changes
        gap = max(0.0, abs(self.val_losses[-1] - self.train_losses[-1]) - 0.05)
        return 0.8 * val_progress + 0.1 * progress(self.train_losses) - 0.2 * gap
