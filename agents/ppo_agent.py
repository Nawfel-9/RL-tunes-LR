"""PPO: learns a distribution of multipliers, and moves it carefully after a few runs."""
import numpy as np
import torch
from torch import nn, optim
from torch.distributions import Normal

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
    """Two outputs from the same layers: the distribution of the action, and the value of the state."""

    def __init__(self, state_dim, hidden_dim=64):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(state_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim), nn.ReLU()
        )
        # The Gaussian is squashed into the valid range, so mean 0 is a multiplier of 1.0
        self.actor_mean = nn.Linear(hidden_dim, 1)
        self.actor_log_std = nn.Parameter(torch.full((1,), -0.5))
        self.critic = nn.Linear(hidden_dim, 1)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=np.sqrt(2))
                nn.init.zeros_(module.bias)
        # Start close to "leave the learning rate unchanged"
        nn.init.orthogonal_(self.actor_mean.weight, gain=0.01)

    def forward(self, state):
        features = self.backbone(state)
        return Normal(self.actor_mean(features), torch.exp(self.actor_log_std.clamp(-20, 2))), self.critic(features)

    @staticmethod
    def log_prob(distribution, action):
        """Log-density of a multiplier under the squashed Gaussian."""
        raw = unsquash(action)
        return distribution.log_prob(raw) - log_squash_slope(raw)


class PPOAgent:
    def __init__(self, state_dim, device, lr=5e-4, gamma=0.99, gae_lambda=0.95, clip=0.2, value_weight=0.5,
                 entropy_weight=0.05, ppo_epochs=10, batch_size=64, episodes_per_update=4):
        self.device = device
        self.gamma, self.gae_lambda, self.clip = gamma, gae_lambda, clip
        self.value_weight, self.entropy_weight = value_weight, entropy_weight
        self.ppo_epochs, self.batch_size = ppo_epochs, batch_size
        self.episodes_per_update, self.episodes = episodes_per_update, 0
        self.policy = ActorCritic(state_dim).to(device)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=lr, eps=1e-5)
        self.steps = []  # (state, action, reward, done, log_prob, value) since the last update

    @torch.no_grad()
    def act(self, state, explore=True):
        """The multiplier, and what the update needs to know about this choice."""
        distribution, value = self.policy(state)
        if not explore:
            return squash(distribution.mean), None
        action = squash(distribution.sample())
        return action, (self.policy.log_prob(distribution, action), value)

    def observe(self, state, action, reward, next_state, done, details):
        self.steps.append((state, action, reward, done, *details))

    def end_episode(self):
        self.episodes += 1
        if self.episodes % self.episodes_per_update == 0:
            self.update()

    def advantages(self, rewards, values, dones):
        """How much better each action was than expected (generalized advantage estimation)."""
        result, running, next_value = torch.zeros_like(values), 0.0, 0.0
        for t in reversed(range(len(rewards))):
            if dones[t]:
                running = next_value = 0.0
            error = rewards[t] + self.gamma * next_value - values[t]
            running = error + self.gamma * self.gae_lambda * running
            result[t], next_value = running, values[t]
        return result

    def update(self):
        """Uses complete runs only, so the last step is always the end of a run."""
        states, actions, rewards, dones, old_log_probs, values = zip(*self.steps)
        self.steps = []
        states, actions, old_log_probs, values = map(torch.cat, (states, actions, old_log_probs, values))
        advantages = self.advantages(rewards, values, dones)
        returns = advantages + values
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        for _ in range(self.ppo_epochs):
            order = np.arange(len(states))
            np.random.shuffle(order)
            for start in range(0, len(order), self.batch_size):
                batch = order[start:start + self.batch_size]
                distribution, new_values = self.policy(states[batch])
                ratio = torch.exp(self.policy.log_prob(distribution, actions[batch]) - old_log_probs[batch])
                clipped = ratio.clamp(1 - self.clip, 1 + self.clip)
                policy_loss = -torch.min(ratio * advantages[batch], clipped * advantages[batch]).mean()
                value_loss = 0.5 * ((new_values - returns[batch]) ** 2).mean()
                # The squashed Gaussian has no closed-form entropy: use a one-sample estimate.
                entropy = (distribution.entropy() + log_squash_slope(distribution.rsample())).mean()

                self.optimizer.zero_grad()
                (policy_loss + self.value_weight * value_loss - self.entropy_weight * entropy).backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5)
                self.optimizer.step()
