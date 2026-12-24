"""Compare the RL agents with standard schedules on CIFAR-10.

    python experiments/compare.py train --agent ppo
    python experiments/compare.py train --agent dqn
    python experiments/compare.py test
    python experiments/compare.py summary

`train` teaches an agent on many short training runs. `test` freezes both agents and
trains fresh networks with every schedule, using new random seeds. Networks are scored
on the CIFAR-10 test images, which neither the agents nor the schedules ever see.

CIFAR-10 is downloaded to data/ on the first run.
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agents import AGENTS
from cifar import load_data
from environment import STATE_SIZE
from policies import SCHEDULES, AgentPolicy, Schedule
from training import DEVICE, run_episode

OUT = ROOT / "experiments" / "results"
POLICIES = ["random", *AGENTS]


class RandomAgent:
    """Draws every multiplier at random. Shows what learning adds."""

    device = DEVICE

    def act(self, state, explore=False):
        return torch.empty((1, 1)).uniform_(0.5, 1.5), None


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_agent(name, episodes, epochs):
    seed_everything(1)
    loaders = load_data(DEVICE)
    policy = AgentPolicy(AGENTS[name](STATE_SIZE, DEVICE))
    log, start = [], time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    for episode in range(1, episodes + 1):
        run = run_episode(policy, loaders, epochs)
        log.append({"reward": sum(run["reward"]), "val_acc": run["val_acc"][-1], "learning_rate": run["learning_rate"]})
        print(f"{name} {episode}/{episodes} reward {log[-1]['reward']:.3f} "
              f"validation {log[-1]['val_acc']:.2f}% {time.time() - start:.0f}s", flush=True)
        (OUT / f"train_{name}.json").write_text(json.dumps(log))
        torch.save({"agent": policy.agent, "normalizer": policy.normalizer}, OUT / f"{name}.pt")


def frozen_policy(name):
    if name in SCHEDULES:
        return Schedule(name)
    saved = torch.load(OUT / f"{'dqn' if name == 'random' else name}.pt", weights_only=False)
    return AgentPolicy(RandomAgent() if name == "random" else saved["agent"], saved["normalizer"], learn=False)


def test(seeds, epochs, names):
    loaders = load_data(DEVICE)
    (OUT / "test").mkdir(parents=True, exist_ok=True)
    for name in names:
        policy, runs = frozen_policy(name), []
        for seed in range(100, 100 + seeds):
            seed_everything(seed)
            runs.append(run_episode(policy, loaders, epochs))
        print(name, [round(run["test_acc"], 2) for run in runs], flush=True)
        (OUT / "test" / f"{name}.json").write_text(json.dumps(runs))


def summary():
    files = {name: OUT / "test" / f"{name}.json" for name in [*SCHEDULES, *POLICIES]}
    runs = {name: json.loads(path.read_text()) for name, path in files.items() if path.exists()}
    print(f"{'schedule':10} {'test accuracy':>16} {'best val loss':>14} {'epochs':>7} {'final LR':>10}")
    for name, group in runs.items():
        acc = np.array([r["test_acc"] for r in group])
        loss = np.mean([min(r["val_loss"]) for r in group])
        epochs = np.mean([len(r["val_loss"]) for r in group])
        lr = np.median([r["learning_rate"][-1] for r in group])
        print(f"{name:10} {acc.mean():9.2f} ± {acc.std(ddof=1):.2f} {loss:14.4f} {epochs:7.1f} {lr:10.1e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["train", "test", "summary"])
    parser.add_argument("--agent", choices=AGENTS, default="ppo")
    parser.add_argument("--episodes", type=int, default=60)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--only", nargs="+", choices=[*SCHEDULES, *POLICIES], default=[*SCHEDULES, *POLICIES],
                        help="schedules to test, to split the work between processes")
    args = parser.parse_args()
    if args.step == "train":
        train_agent(args.agent, args.episodes, args.epochs)
    elif args.step == "test":
        test(args.seeds, args.epochs, args.only)
    else:
        summary()
