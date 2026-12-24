"""
PPO Agent for adaptive learning rate scheduling.

Implements Proximal Policy Optimization with:
- Actor-critic architecture with shared backbone
- Continuous action space (LR multipliers)
- Learned standard deviation with entropy bonus
- GAE (Generalized Advantage Estimation)
- Clipped surrogate objective
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from collections import deque


# Valid range of the learning-rate multiplier.
ACTION_LOW, ACTION_HIGH = 0.5, 1.5
_EDGE = 1e-4  # Keeps actions off the exact bounds, where log_prob is infinite


def squash(raw):
    """Map an unbounded value to a multiplier in [ACTION_LOW, ACTION_HIGH]."""
    unit = torch.sigmoid(raw).clamp(_EDGE, 1 - _EDGE)
    return ACTION_LOW + (ACTION_HIGH - ACTION_LOW) * unit


def unsquash(action):
    """Inverse of squash()."""
    unit = (action - ACTION_LOW) / (ACTION_HIGH - ACTION_LOW)
    return torch.logit(unit.clamp(_EDGE, 1 - _EDGE))


def log_squash_slope(raw):
    """log |d squash(raw) / d raw|, the change-of-variables term for log_prob."""
    return np.log(ACTION_HIGH - ACTION_LOW) + nn.functional.logsigmoid(raw) + nn.functional.logsigmoid(-raw)


class ActorCritic(nn.Module):
    """Shared backbone with separate actor and critic heads."""
    
    def __init__(self, state_dim, action_dim=1, hidden_dim=64):
        super(ActorCritic, self).__init__()
        
        # Shared backbone
        self.backbone = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        
        # Actor head (outputs mean and log_std for Gaussian policy)
        self.actor_mean = nn.Linear(hidden_dim, action_dim)
        # The Gaussian is squashed into the valid range, so mean 0 is a multiplier of 1.0
        self.actor_log_std = nn.Parameter(torch.full((action_dim,), -0.5))  # Learned std
        
        # Critic head (outputs state value)
        self.critic = nn.Linear(hidden_dim, 1)
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Orthogonal initialization for better gradient flow."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=np.sqrt(2))
                nn.init.constant_(module.bias, 0.0)
        # Start close to "leave the learning rate unchanged"
        nn.init.orthogonal_(self.actor_mean.weight, gain=0.01)
    
    def forward(self, state):
        """Forward pass through both actor and critic."""
        features = self.backbone(state)
        
        # Actor outputs
        action_mean = self.actor_mean(features)
        action_std = torch.exp(self.actor_log_std.clamp(-20, 2))  # Clamp for numerical stability
        
        # Critic output
        value = self.critic(features)
        
        return action_mean, action_std, value
    
    def get_action(self, state, deterministic=False):
        """Sample action from policy."""
        action_mean, action_std, value = self.forward(state)
        
        if deterministic:
            return squash(action_mean), None, value
        
        action = squash(torch.distributions.Normal(action_mean, action_std).sample())
        return action, self._log_prob(action_mean, action_std, action), value

    @staticmethod
    def _log_prob(action_mean, action_std, action):
        """Log-density of a multiplier under the squashed Gaussian."""
        raw = unsquash(action)
        log_prob = torch.distributions.Normal(action_mean, action_std).log_prob(raw) - log_squash_slope(raw)
        return log_prob.sum(dim=-1, keepdim=True)
    
    def evaluate_actions(self, state, action):
        """Evaluate log_prob and entropy for given state-action pairs."""
        action_mean, action_std, value = self.forward(state)
        
        log_prob = self._log_prob(action_mean, action_std, action)
        # The squashed Gaussian has no closed-form entropy: use a one-sample estimate.
        dist = torch.distributions.Normal(action_mean, action_std)
        entropy = (dist.entropy() + log_squash_slope(dist.rsample())).sum(dim=-1, keepdim=True)
        
        return log_prob, entropy, value


class RolloutBuffer:
    """Buffer for storing trajectories during rollout."""
    
    def __init__(self):
        self.states = []
        self.actions = []
        self.rewards = []
        self.values = []
        self.log_probs = []
        self.dones = []
    
    def push(self, state, action, reward, value, log_prob, done):
        self.states.append(state)
        self.actions.append(action)
        self.rewards.append(reward)
        self.values.append(value)
        self.log_probs.append(log_prob)
        self.dones.append(done)
    
    def get(self):
        """Return all stored data as tensors."""
        states = torch.cat(self.states, dim=0)
        actions = torch.cat(self.actions, dim=0)
        rewards = torch.tensor(self.rewards, dtype=torch.float32).unsqueeze(1)
        values = torch.cat(self.values, dim=0)
        log_probs = torch.cat(self.log_probs, dim=0)
        dones = torch.tensor(self.dones, dtype=torch.float32).unsqueeze(1)
        
        return states, actions, rewards, values, log_probs, dones
    
    def clear(self):
        self.states.clear()
        self.actions.clear()
        self.rewards.clear()
        self.values.clear()
        self.log_probs.clear()
        self.dones.clear()
    
    def __len__(self):
        return len(self.rewards)


class PPOAgent:
    """PPO agent with continuous action space for LR multiplier selection."""
    
    def __init__(
        self,
        state_dim,
        action_dim=1,
        hidden_dim=64,
        lr=3e-4,
        gamma=0.99,
        gae_lambda=0.95,
        clip_epsilon=0.2,
        value_coef=0.5,
        entropy_coef=0.01,
        max_grad_norm=0.5,
        ppo_epochs=10,
        batch_size=64,
        min_std=0.05,
        device=None
    ):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_epsilon = clip_epsilon
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.max_grad_norm = max_grad_norm
        self.ppo_epochs = ppo_epochs
        self.batch_size = batch_size
        self.min_std = min_std
        self.device = device if device is not None else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Actor-Critic network
        self.policy = ActorCritic(state_dim, action_dim, hidden_dim).to(self.device)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=lr, eps=1e-5)
        
        # Rollout buffer
        self.buffer = RolloutBuffer()
        
        # Training metrics
        self.policy_losses = []
        self.value_losses = []
        self.entropy_values = []
        self.total_steps = 0
    
    def act(self, state, deterministic=False):
        """Select action given current state."""
        state = state.to(self.device)
        
        with torch.no_grad():
            action, log_prob, value = self.policy.get_action(state, deterministic)
        
        self.total_steps += 1
        return action, log_prob, value
    
    def observe(self, state, action, reward, next_state, done, log_prob, value):
        """Store transition in rollout buffer."""
        self.buffer.push(state, action, reward, value, log_prob, done)
    
    def compute_gae(self, rewards, values, dones, next_value):
        """Compute Generalized Advantage Estimation."""
        advantages = []
        gae = 0
        
        # Add next_value to values for bootstrapping
        values_extended = torch.cat([values, next_value], dim=0)
        
        # Compute advantages in reverse order
        for t in reversed(range(len(rewards))):
            next_value_t = values_extended[t + 1]
            next_non_terminal = 1.0 - dones[t]
            
            delta = rewards[t] + self.gamma * next_value_t * next_non_terminal - values[t]
            gae = delta + self.gamma * self.gae_lambda * next_non_terminal * gae
            advantages.insert(0, gae)
        
        advantages = torch.stack(advantages)
        returns = advantages + values
        
        return advantages, returns
    
    def update(self, next_state=None):
        """Update policy using PPO algorithm."""
        if len(self.buffer) == 0:
            return {}
        
        # Get data from buffer
        states, actions, rewards, values, old_log_probs, dones = self.buffer.get()
        
        # Move to device
        states = states.to(self.device)
        actions = actions.to(self.device)
        rewards = rewards.to(self.device)
        values = values.to(self.device)
        old_log_probs = old_log_probs.to(self.device)
        dones = dones.to(self.device)
        
        # Compute next value for GAE
        if next_state is not None:
            with torch.no_grad():
                _, _, next_value = self.policy.get_action(next_state.to(self.device))
        else:
            next_value = torch.zeros((1, 1), device=self.device)
        
        # Compute advantages and returns
        advantages, returns = self.compute_gae(rewards, values, dones, next_value)
        
        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # PPO update for multiple epochs
        policy_losses = []
        value_losses = []
        entropy_values = []
        
        for _ in range(self.ppo_epochs):
            # Mini-batch updates
            indices = np.arange(len(states))
            np.random.shuffle(indices)
            
            for start in range(0, len(states), self.batch_size):
                end = start + self.batch_size
                batch_indices = indices[start:end]
                
                batch_states = states[batch_indices]
                batch_actions = actions[batch_indices]
                batch_old_log_probs = old_log_probs[batch_indices]
                batch_advantages = advantages[batch_indices]
                batch_returns = returns[batch_indices]
                
                # Evaluate actions with current policy
                new_log_probs, entropy, new_values = self.policy.evaluate_actions(
                    batch_states, batch_actions
                )
                
                # Compute policy loss (clipped surrogate objective)
                ratio = torch.exp(new_log_probs - batch_old_log_probs)
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * batch_advantages
                policy_loss = -torch.min(surr1, surr2).mean()
                
                # Compute value loss
                value_loss = 0.5 * ((new_values - batch_returns) ** 2).mean()
                
                # Compute entropy bonus
                entropy_loss = -entropy.mean()
                
                # Total loss
                loss = policy_loss + self.value_coef * value_loss + self.entropy_coef * entropy_loss
                
                # Optimize
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.optimizer.step()
                
                policy_losses.append(policy_loss.item())
                value_losses.append(value_loss.item())
                entropy_values.append(entropy.mean().item())
        
        # Clear buffer
        self.buffer.clear()
        
        # Store metrics
        metrics = {
            'policy_loss': np.mean(policy_losses),
            'value_loss': np.mean(value_losses),
            'entropy': np.mean(entropy_values),
            'total_steps': self.total_steps
        }
        
        self.policy_losses.append(metrics['policy_loss'])
        self.value_losses.append(metrics['value_loss'])
        self.entropy_values.append(metrics['entropy'])
        
        return metrics
    
    def get_current_std(self):
        """Get current standard deviation of policy (for logging)."""
        with torch.no_grad():
            std = torch.exp(self.policy.actor_log_std).mean().item()
        return std
    
    def save(self, path):
        """Save agent state."""
        torch.save({
            'policy_state_dict': self.policy.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'total_steps': self.total_steps
        }, path)
    
    def load(self, path):
        """Load agent state."""
        checkpoint = torch.load(path)
        self.policy.load_state_dict(checkpoint['policy_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.total_steps = checkpoint['total_steps']
