import random
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import training
from agents import AGENTS, DQNAgent, PPOAgent
from agents.ppo_agent import squash, unsquash
from environment import STATE_SIZE, Observer, RunningNormalizer
from networks import NETWORKS
from policies import SCHEDULES, AgentPolicy, Schedule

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
    agent = DQNAgent(state_dim=3, device=CPU, batch_size=64, lr=1e-3, eps_start=1.0, eps_end=1.0)
    state = torch.zeros(1, 3)
    for _ in range(1500):
        action, _ = agent.act(state)
        agent.observe(state, action, reward_for(action.item(), best), None, done=True)
    assert agent.act(state, explore=False)[0].item() == pytest.approx(best, abs=0.1)


def test_dqn_bootstraps_from_the_next_state():
    agent = DQNAgent(state_dim=1, device=CPU, batch_size=32, gamma=0.5, lr=3e-3, eps_start=1.0, eps_end=1.0)
    start, end = torch.zeros(1, 1), torch.ones(1, 1)
    for _ in range(200):  # start -> end pays 0, end -> terminal pays 1
        agent.memory.append((start, agent.act(start)[0], 0.0, end))
        agent.memory.append((end, agent.act(end)[0], 1.0, None))
    for step in range(800):
        agent.learn()
        if step % 50 == 0:
            agent.end_episode()
    assert agent.best_action(agent.policy_net, end)[1].item() == pytest.approx(1.0, abs=0.1)
    assert agent.best_action(agent.policy_net, start)[1].item() == pytest.approx(0.5, abs=0.1)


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
    actions, (log_prob, _) = agent.act(states)
    again = agent.policy.log_prob(agent.policy(states)[0], actions)
    assert torch.allclose(log_prob, again, atol=1e-4)
    raw = torch.linspace(-5, 5, 11)
    assert torch.allclose(unsquash(squash(raw)), raw, atol=1e-2)


def test_ppo_density_integrates_to_one():
    agent = PPOAgent(state_dim=4, device=CPU)
    grid = torch.linspace(0.5005, 1.4995, 4000).unsqueeze(1)
    with torch.no_grad():
        log_prob = agent.policy.log_prob(agent.policy(torch.zeros(4000, 4))[0], grid)
    assert torch.trapezoid(log_prob.exp().squeeze(), grid.squeeze()).item() == pytest.approx(1.0, abs=0.01)


@pytest.mark.parametrize("best", [0.7, 1.3])
def test_ppo_learns_which_multiplier_pays(best):
    agent = PPOAgent(state_dim=3, lr=3e-3, device=CPU)
    state = torch.zeros(1, 3)
    for _ in range(40):
        for _ in range(128):
            action, details = agent.act(state)
            agent.observe(state, action, reward_for(action.item(), best), None, True, details)
        agent.update()
    assert agent.act(state, explore=False)[0].item() == pytest.approx(best, abs=0.1)


def batches(count=8):
    return [(torch.randn(4, 3, 32, 32), torch.randint(0, 10, (4,))) for _ in range(count)]


@pytest.mark.parametrize("name", [*AGENTS, *SCHEDULES])
def test_every_policy_controls_a_real_training(name, monkeypatch):
    monkeypatch.setattr(training, "DEVICE", CPU)
    policy = Schedule(name) if name in SCHEDULES else AgentPolicy(AGENTS[name](STATE_SIZE, CPU))
    loaders = batches(), batches(2), batches(2)
    for _ in range(4):  # PPO learns after four runs
        run = training.run_episode(policy, loaders, num_epochs=3)
    assert {len(values) for key, values in run.items() if key != "test_acc"} == {3}
    rates = [training.START_RATE, *run["learning_rate"]]
    if name in AGENTS:
        assert all(0.5 <= after / before <= 1.5 for before, after in zip(rates, rates[1:]))
        assert all(run["reward"])
    elif name == "cosine":
        assert run["learning_rate"] == pytest.approx([1e-3, 0.75e-3, 0.25e-3])


def test_a_run_stops_without_progress_or_at_the_target(monkeypatch):
    monkeypatch.setattr(training, "DEVICE", CPU)
    monkeypatch.setattr(training, "run_epoch", lambda *args: (0.6, 90.0))
    lengths = [len(training.run_episode(Schedule("constant"), [None] * 3, 20, patience=4, accuracy_target=target)["reward"])
               for target in (None, 80)]
    assert lengths == [4, 1]


def test_state_and_reward():
    observer = Observer(num_epochs=10, val_loss=2.0, val_acc=10.0)
    observer.actions.append(0.8)
    observer.add_epoch(train_loss=1.5, train_acc=40.0, val_loss=1.6, val_acc=30.0)
    state = observer.state(learning_rate=0.001)
    assert len(state) == STATE_SIZE
    assert state[:7] == pytest.approx([0.1, 1.6, 0.3, 0.4, 0.001, 0.4, -0.1])
    assert state[-1] == state[11] == pytest.approx(0.8) and state[-2] == 1.0
    expected = 0.8 * (np.log(2 / 1.6) - 0.01) + 0.1 * np.log(2 / 1.5) - 0.2 * 0.05
    assert observer.reward() == pytest.approx(expected)


def test_normalizer_matches_the_whole_history():
    values = np.random.default_rng(0).normal(3, 2, size=(50, 4)).astype(np.float32)
    normalizer = RunningNormalizer(4)
    for row in values:
        normalizer.update(row)
    assert normalizer.mean == pytest.approx(values.mean(axis=0), rel=1e-4)
    assert normalizer.var == pytest.approx(values.var(axis=0), rel=1e-4)


@pytest.mark.parametrize("name", NETWORKS)
def test_networks_give_one_score_per_class(name):
    assert NETWORKS[name](100)(torch.randn(2, 3, 32, 32)).shape == (2, 100)
