import torch
import torch.nn as nn
import torch.optim as optim
import random
import numpy as np
from collections import namedtuple, deque

Transition = namedtuple('Transition', ('state', 'action', 'reward', 'next_state'))

class QNetwork(nn.Module):
    def __init__(self, state_dim, action_dim, continuous=True):
        super(QNetwork, self).__init__()
        self.continuous = continuous
        self.fc1 = nn.Linear(state_dim, 64)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Linear(64, 32)
        self.relu2 = nn.ReLU()
        self.fc3 = nn.Linear(32, action_dim)

    def forward(self, x):
        x = self.relu1(self.fc1(x))
        x = self.relu2(self.fc2(x))
        x = self.fc3(x)
        if self.continuous:
            # Output continuous action (LR multiplier) in range [0.5, 1.5]
            x = torch.sigmoid(x) + 0.5  # Maps to [0.5, 1.5]
        return x

class ReplayBuffer:
    def __init__(self, capacity):
        self.memory = deque([], maxlen=capacity)

    def push(self, *args):
        self.memory.append(Transition(*args))

    def sample(self, batch_size):
        return random.sample(self.memory, batch_size)

    def __len__(self):
        return len(self.memory)

class RLAgent:
    def __init__(self, state_dim, action_dim=1, replay_capacity=10000, batch_size=128, gamma=0.99, 
                 eps_start=0.9, eps_end=0.05, eps_decay=1000, device=None, continuous=True):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.batch_size = batch_size
        self.gamma = gamma
        self.eps_start = eps_start
        self.eps_end = eps_end
        self.eps_decay = eps_decay
        self.steps_done = 0
        self.continuous = continuous
        self.device = device if device is not None else torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        self.policy_net = QNetwork(state_dim, action_dim, continuous=continuous).to(self.device)
        self.target_net = QNetwork(state_dim, action_dim, continuous=continuous).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=1e-4)
        self.memory = ReplayBuffer(replay_capacity)

    def act(self, state):
        """Select action using epsilon-greedy policy."""
        eps_threshold = self.eps_end + (self.eps_start - self.eps_end) * \
            np.exp(-1. * self.steps_done / self.eps_decay)
        self.steps_done += 1
        state = state.to(self.device)
        
        if self.continuous:
            # Continuous action space
            if random.random() > eps_threshold:
                # Exploit: use network's output
                with torch.no_grad():
                    action = self.policy_net(state)
            else:
                # Explore: add noise to network output
                with torch.no_grad():
                    action = self.policy_net(state)
                noise = torch.randn_like(action) * 0.1  # Gaussian noise
                action = action + noise
                action = torch.clamp(action, 0.5, 1.5)  # Clamp to valid range
            
            return action
        else:
            # Discrete action space (legacy)
            if random.random() > eps_threshold:
                with torch.no_grad():
                    return self.policy_net(state).max(1)[1].view(1, 1)
            else:
                return torch.tensor([[random.randrange(self.action_dim)]], dtype=torch.long, device=self.device)

    def learn(self):
        if len(self.memory) < self.batch_size:
            return
        transitions = self.memory.sample(self.batch_size)
        batch = Transition(*zip(*transitions))

        non_final_mask = torch.tensor(tuple(map(lambda s: s is not None, batch.next_state)), dtype=torch.bool, device=self.device)
        non_final_next_states = torch.cat([s for s in batch.next_state if s is not None])

        state_batch = torch.cat(batch.state)
        action_batch = torch.cat(batch.action)
        reward_batch = torch.cat(batch.reward)

        if self.continuous:
            # For continuous actions, use the action directly as input to compute Q(s, a)
            # We'll use a simple MSE loss between predicted and target Q-values
            state_action_values = self.policy_net(state_batch)  # Output is the action (which is Q-value proxy)
            
            next_state_values = torch.zeros(self.batch_size, device=self.device)
            with torch.no_grad():
                if len(non_final_next_states) > 0:
                    next_actions = self.target_net(non_final_next_states)
                    # Use the action magnitude as Q-value approximation
                    next_state_values[non_final_mask] = next_actions.squeeze()
            
            expected_state_action_values = (next_state_values.unsqueeze(1) * self.gamma) + reward_batch
            
            criterion = nn.SmoothL1Loss()
            loss = criterion(state_action_values, expected_state_action_values)
        else:
            # Discrete action space (legacy)
            state_action_values = self.policy_net(state_batch).gather(1, action_batch)
            
            next_state_values = torch.zeros(self.batch_size, device=self.device)
            next_state_values[non_final_mask] = self.target_net(non_final_next_states).max(1)[0].detach()
            
            expected_state_action_values = (next_state_values * self.gamma) + reward_batch
            
            criterion = nn.SmoothL1Loss()
            loss = criterion(state_action_values, expected_state_action_values.unsqueeze(1))

        self.optimizer.zero_grad()
        loss.backward()
        for param in self.policy_net.parameters():
            param.grad.data.clamp_(-1, 1)
        self.optimizer.step()

    def update_target_net(self):
        self.target_net.load_state_dict(self.policy_net.state_dict())
