"""Who chooses the learning rate: a standard schedule or an agent."""
import torch
from torch.optim import lr_scheduler

from environment import Observer, RunningNormalizer

SCHEDULES = {
    "constant": lambda optimizer, epochs: None,
    "steplr": lambda optimizer, epochs: lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5),
    "cosine": lambda optimizer, epochs: lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs),
    "plateau": lambda optimizer, epochs: lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5),
}


class Schedule:
    def __init__(self, name):
        self.name = name

    def start(self, optimizer, num_epochs, val_loss, val_acc):
        self.scheduler = SCHEDULES[self.name](optimizer, num_epochs)

    def before_epoch(self):
        """The schedule has already set the learning rate after the previous epoch."""

    def after_epoch(self, train_loss, train_acc, val_loss, val_acc, done, bonus):
        if self.name == "plateau":
            self.scheduler.step(val_loss)
        elif self.scheduler:
            self.scheduler.step()
        return 0.0

    def end(self):
        pass


class AgentPolicy:
    """Multiplies the learning rate by the choice of an agent, before each epoch."""

    def __init__(self, agent, normalizer=None, learn=True):
        self.agent = agent
        self.normalizer = normalizer or RunningNormalizer()
        self.learn = learn  # False: no exploration and no update, to test the agent

    def start(self, optimizer, num_epochs, val_loss, val_acc):
        self.optimizer = optimizer
        self.observer = Observer(num_epochs, val_loss, val_acc)
        self.state = self._state()

    def _state(self):
        values = self.observer.state(self.optimizer.param_groups[0]["lr"])
        if self.learn:
            self.normalizer.update(values)
        return torch.from_numpy(self.normalizer.normalize(values)).float().unsqueeze(0).to(self.agent.device)

    def before_epoch(self):
        self.action, self.details = self.agent.act(self.state, explore=self.learn)
        multiplier = self.action.item()
        self.observer.actions.append(multiplier)
        for group in self.optimizer.param_groups:
            group["lr"] = max(group["lr"] * multiplier, 1e-8)

    def after_epoch(self, train_loss, train_acc, val_loss, val_acc, done, bonus):
        self.observer.add_epoch(train_loss, train_acc, val_loss, val_acc)
        reward = self.observer.reward() + bonus
        next_state = self._state()
        if self.learn:
            self.agent.observe(self.state, self.action, reward, next_state, done, self.details)
        self.state = next_state
        return reward

    def end(self):
        if self.learn:
            self.agent.end_episode()
