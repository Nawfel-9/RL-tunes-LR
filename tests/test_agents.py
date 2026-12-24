import random
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import training_loops
from agents import PPOAgent, RLAgent
from agents.ppo_agent import squash, unsquash

CPU = torch.device("cpu")


@pytest.fixture(autouse=True)
def seed():
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)


def reward_for(action, best):
    return -4.0 * (action - best) ** 2


@pytest.mark.parametrize("best", [0.7, 1.3])
def test_dqn_learns_which_multiplier_pays(best):
    agent = RLAgent(state_dim=3, batch_size=64, device=CPU, eps_start=1.0, eps_end=1.0)
    agent.optimizer.param_groups[0]["lr"] = 1e-3
    state = torch.zeros(1, 3)
    for _ in range(1500):
        action = agent.act(state)
        agent.memory.push(state, action, torch.tensor([reward_for(action.item(), best)]), None)
        agent.learn()
    agent.eps_start = agent.eps_end = 0.0
    assert agent.act(state).item() == pytest.approx(best, abs=0.1)


def test_dqn_bootstraps_from_the_next_state():
    agent = RLAgent(state_dim=1, batch_size=32, gamma=0.5, device=CPU, eps_start=1.0, eps_end=1.0)
    agent.optimizer.param_groups[0]["lr"] = 3e-3
    start, end = torch.zeros(1, 1), torch.ones(1, 1)
    for _ in range(200):  # start -> end pays 0, end -> terminal pays 1
        agent.memory.push(start, agent.act(start), torch.tensor([0.0]), end)
        agent.memory.push(end, agent.act(end), torch.tensor([1.0]), None)
    for step in range(800):
        agent.learn()
        if step % 50 == 0:
            agent.update_target_net()
    assert agent._best_action(agent.policy_net, end)[1].item() == pytest.approx(1.0, abs=0.1)
    assert agent._best_action(agent.policy_net, start)[1].item() == pytest.approx(0.5, abs=0.1)


def test_ppo_starts_neutral_and_inside_the_range():
    agent = PPOAgent(state_dim=22, device=CPU)
    actions = torch.cat([agent.act(torch.randn(1, 22))[0] for _ in range(1000)])
    assert actions.min() >= 0.5 and actions.max() <= 1.5
    assert actions.mean().item() == pytest.approx(1.0, abs=0.05)
    at_edge = ((actions < 0.501) | (actions > 1.499)).float().mean()
    assert at_edge < 0.01


def test_ppo_log_prob_matches_the_stored_action():
    agent = PPOAgent(state_dim=4, device=CPU)
    states = torch.randn(256, 4)
    actions, log_prob, _ = agent.act(states)
    again, _, _ = agent.policy.evaluate_actions(states, actions)
    assert torch.allclose(log_prob, again, atol=1e-4)
    raw = torch.linspace(-5, 5, 11)
    assert torch.allclose(unsquash(squash(raw)), raw, atol=1e-2)


def test_ppo_density_integrates_to_one():
    agent = PPOAgent(state_dim=4, device=CPU)
    grid = torch.linspace(0.5005, 1.4995, 4000).unsqueeze(1)
    with torch.no_grad():
        log_prob, _, _ = agent.policy.evaluate_actions(torch.zeros(4000, 4), grid)
    assert torch.trapezoid(log_prob.exp().squeeze(), grid.squeeze()).item() == pytest.approx(1.0, abs=0.01)


@pytest.mark.parametrize("best", [0.7, 1.3])
def test_ppo_learns_which_multiplier_pays(best):
    agent = PPOAgent(state_dim=3, lr=3e-3, device=CPU)
    state = torch.zeros(1, 3)
    for _ in range(40):
        for _ in range(128):
            action, log_prob, value = agent.act(state)
            agent.observe(state, action, reward_for(action.item(), best), None, True, log_prob, value)
        agent.update()
    assert agent.act(state, deterministic=True)[0].item() == pytest.approx(best, abs=0.1)


@pytest.mark.parametrize("agent, scheduler", [("dqn", None), ("ppo", None), ("dqn", "cosine")])
def test_experiment_runs_all_epochs_and_plots_real_train_accuracy(agent, scheduler, monkeypatch):
    plots = {}
    monkeypatch.setattr(training_loops, "DEVICE", CPU)
    monkeypatch.setattr(training_loops, "save_metric_plot",
                        lambda x, series, labels, title, ylabel, name: plots.update({name: series}))
    monkeypatch.setattr(training_loops, "train_epoch", lambda *args: (0.5, 97.0))
    monkeypatch.setattr(training_loops, "evaluate_epoch", lambda *args: (0.6, 90.0))
    loader = DataLoader(TensorDataset(torch.randn(4, 3, 32, 32), torch.zeros(4, dtype=torch.long)))
    training_loops.run_experiment(loader, loader, num_episodes=2, num_epochs=3, agent_type=agent,
                                  baseline_scheduler=scheduler, ppo_update_frequency=1)
    gap = next(series[0] for name, series in plots.items() if name.endswith("generalization_gap.png"))
    assert gap == pytest.approx([7.0, 7.0, 7.0])  # 3 epochs, although 90% is above the old 80% stop
