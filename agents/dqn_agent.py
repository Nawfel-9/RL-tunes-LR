"""DQN: learns the value of each multiplier in each state, then takes the best one."""
import random
from collections import deque

import numpy as np
import torch
from torch import nn, optim

# Valid range of the learning-rate multiplier.
ACTION_LOW, ACTION_HIGH = 0.5, 1.5


class QNetwork(nn.Module):
    """Estimates Q(state, multiplier)."""

    def __init__(self, state_dim):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(state_dim + 1, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1)
        )

    def forward(self, state, action):
        # Center the multiplier so that its scale matches the normalized state.
        return self.layers(torch.cat([state, (action - 1.0) * 2.0], dim=1))


class DQNAgent:
    def __init__(self, state_dim, device, batch_size=128, gamma=0.99, lr=1e-4,
                 eps_start=0.9, eps_end=0.05, eps_decay=1000):
        self.device = device
        self.batch_size, self.gamma = batch_size, gamma
        self.eps_start, self.eps_end, self.eps_decay = eps_start, eps_end, eps_decay
        self.steps_done = 0
        # Multipliers compared when looking for the best action in a state.
        self.candidates = torch.linspace(ACTION_LOW, ACTION_HIGH, 21, device=device)

        self.policy_net = QNetwork(state_dim).to(device)
        self.target_net = QNetwork(state_dim).to(device).eval()
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        self.memory = deque(maxlen=10000)

    @torch.no_grad()
    def best_action(self, net, states):
        """The best candidate multiplier and its value, for each state."""
        count = len(self.candidates)
        actions = self.candidates.repeat(len(states)).unsqueeze(1)
        values = net(states.repeat_interleave(count, dim=0), actions).view(len(states), count)
        best_value, best_index = values.max(dim=1)
        return self.candidates[best_index].unsqueeze(1), best_value

    def act(self, state, explore=True):
        """The multiplier, and None: DQN has no other detail to remember."""
        if explore:
            threshold = self.eps_end + (self.eps_start - self.eps_end) * np.exp(-self.steps_done / self.eps_decay)
            self.steps_done += 1
            if random.random() <= threshold:
                return torch.empty((1, 1), device=self.device).uniform_(ACTION_LOW, ACTION_HIGH), None
        return self.best_action(self.policy_net, state)[0], None

    def observe(self, state, action, reward, next_state, done, details=None):
        self.memory.append((state, action, reward, None if done else next_state))
        self.learn()

    def learn(self):
        if len(self.memory) < self.batch_size:
            return
        states, actions, rewards, next_states = zip(*random.sample(self.memory, self.batch_size))
        target = torch.tensor(rewards, dtype=torch.float32, device=self.device)
        continues = torch.tensor([state is not None for state in next_states], device=self.device)
        if continues.any():
            following = torch.cat([state for state in next_states if state is not None])
            target[continues] += self.gamma * self.best_action(self.target_net, following)[1]

        taken = self.policy_net(torch.cat(states), torch.cat(actions)).squeeze(1)
        loss = nn.functional.smooth_l1_loss(taken, target)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_value_(self.policy_net.parameters(), 1)
        self.optimizer.step()

    def end_episode(self):
        self.target_net.load_state_dict(self.policy_net.state_dict())
