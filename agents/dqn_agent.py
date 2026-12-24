import torch
import torch.nn as nn
import torch.optim as optim
import random
import numpy as np
from collections import namedtuple, deque

Transition = namedtuple('Transition', ('state', 'action', 'reward', 'next_state'))

# Valid range of the learning-rate multiplier.
ACTION_LOW, ACTION_HIGH = 0.5, 1.5


class QNetwork(nn.Module):
    """
    Estimates Q-values.

    continuous=True:  Q(s, a), with the multiplier as an extra input and one output.
    continuous=False: one Q-value per discrete action.
    """
    def __init__(self, state_dim, action_dim, continuous=True):
        super(QNetwork, self).__init__()
        self.continuous = continuous
        self.fc1 = nn.Linear(state_dim + action_dim if continuous else state_dim, 64)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Linear(64, 32)
        self.relu2 = nn.ReLU()
        self.fc3 = nn.Linear(32, 1 if continuous else action_dim)

    def forward(self, state, action=None):
        # Center the multiplier so that its scale matches the normalized state.
        x = torch.cat([state, (action - 1.0) * 2.0], dim=1) if self.continuous else state
        x = self.relu1(self.fc1(x))
        x = self.relu2(self.fc2(x))
        return self.fc3(x)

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
                 eps_start=0.9, eps_end=0.05, eps_decay=1000, device=None, continuous=True, action_candidates=21):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.batch_size = batch_size
        self.gamma = gamma
        self.eps_start = eps_start
        self.eps_end = eps_end
        self.eps_decay = eps_decay
        self.steps_done = 0
        if continuous and action_dim != 1:
            raise ValueError("The continuous agent supports a single action (the LR multiplier).")
        self.continuous = continuous
        self.device = device if device is not None else torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # Multipliers compared when looking for the best action in a state.
        self.candidates = torch.linspace(ACTION_LOW, ACTION_HIGH, action_candidates, device=self.device)

        self.policy_net = QNetwork(state_dim, action_dim, continuous=continuous).to(self.device)
        self.target_net = QNetwork(state_dim, action_dim, continuous=continuous).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=1e-4)
        self.memory = ReplayBuffer(replay_capacity)

    def _best_action(self, net, states):
        """Return the best candidate multiplier and its Q-value for each state."""
        count = len(self.candidates)
        repeated = states.repeat_interleave(count, dim=0)
        actions = self.candidates.repeat(len(states)).unsqueeze(1)
        q_values = net(repeated, actions).view(len(states), count)
        best_q, best_index = q_values.max(dim=1)
        return self.candidates[best_index].unsqueeze(1), best_q

    def act(self, state, greedy=False):
        """Select action using epsilon-greedy policy (greedy=True: never explore)."""
        if greedy:
            with torch.no_grad():
                state = state.to(self.device)
                if self.continuous:
                    return self._best_action(self.policy_net, state)[0]
                return self.policy_net(state).max(1)[1].view(1, 1)
        eps_threshold = self.eps_end + (self.eps_start - self.eps_end) * \
            np.exp(-1. * self.steps_done / self.eps_decay)
        self.steps_done += 1
        state = state.to(self.device)
        
        if self.continuous:
            # Continuous action space
            if random.random() > eps_threshold:
                # Exploit: take the multiplier with the highest Q-value
                with torch.no_grad():
                    return self._best_action(self.policy_net, state)[0]
            # Explore: any multiplier in the valid range
            return torch.empty((len(state), 1), device=self.device).uniform_(ACTION_LOW, ACTION_HIGH)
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
        next_states = [s for s in batch.next_state if s is not None]

        state_batch = torch.cat(batch.state)
        action_batch = torch.cat(batch.action)
        reward_batch = torch.cat(batch.reward)

        # Q-values of the actions that were actually taken, shape (batch,)
        if self.continuous:
            q_taken = self.policy_net(state_batch, action_batch).squeeze(1)
        else:
            q_taken = self.policy_net(state_batch).gather(1, action_batch).squeeze(1)

        next_q = torch.zeros(self.batch_size, device=self.device)
        if next_states:
            next_states = torch.cat(next_states)
            with torch.no_grad():
                if self.continuous:
                    next_q[non_final_mask] = self._best_action(self.target_net, next_states)[1]
                else:
                    next_q[non_final_mask] = self.target_net(next_states).max(1)[0]

        target = reward_batch.view(-1) + self.gamma * next_q
        loss = nn.functional.smooth_l1_loss(q_taken, target)

        self.optimizer.zero_grad()
        loss.backward()
        for param in self.policy_net.parameters():
            param.grad.data.clamp_(-1, 1)
        self.optimizer.step()

    def update_target_net(self):
        self.target_net.load_state_dict(self.policy_net.state_dict())
