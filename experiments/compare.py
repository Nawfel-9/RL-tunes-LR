"""Compare the RL agents with standard schedules on CIFAR-10.

    python experiments/compare.py train --agent ppo
    python experiments/compare.py train --agent dqn
    python experiments/compare.py test
    python experiments/compare.py summary

`train` teaches an agent on many short training runs. `test` freezes both agents and
trains fresh networks with every schedule, using new random seeds. Networks are scored
on the CIFAR-10 test images, which neither the agents nor the schedules ever see.

CIFAR-10 is expected in data/ and is kept in GPU memory, which makes an epoch much
faster than with the DataLoader of main.py.
"""

import argparse
import contextlib
import io
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torchvision import datasets

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from training_loops import DEVICE, run_experiment

OUT = ROOT / "experiments" / "results"
SCHEDULES = ["constant", "steplr", "cosine", "plateau"]
POLICIES = ["random", "dqn", "ppo"]


class GpuBatches:
    """Images held on the GPU, normalised like utils.get_cifar_loaders."""

    def __init__(self, images, labels, batch_size=128, shuffle=False):
        x = torch.as_tensor(images).permute(0, 3, 1, 2).float().div(255).sub(0.5).div(0.5)
        self.x, self.y = x.to(DEVICE), torch.as_tensor(labels).to(DEVICE)
        self.batch_size, self.shuffle = batch_size, shuffle

    def __len__(self):
        return -(-len(self.x) // self.batch_size)

    def __iter__(self):
        n = len(self.x)
        order = torch.randperm(n, device=DEVICE) if self.shuffle else torch.arange(n, device=DEVICE)
        for index in order.split(self.batch_size):
            yield self.x[index], self.y[index]


def load_data():
    """40,000 images for training, 10,000 for validation, 10,000 for the final score."""
    train = datasets.CIFAR10(ROOT / "data", train=True)
    test = datasets.CIFAR10(ROOT / "data", train=False)
    order = np.random.default_rng(0).permutation(len(train.data))
    labels = np.array(train.targets)
    a, b = order[:40000], order[40000:]
    return (
        GpuBatches(train.data[a], labels[a], shuffle=True),
        GpuBatches(train.data[b], labels[b]),
        GpuBatches(test.data, np.array(test.targets)),
    )


class RandomAgent:
    """Draws every multiplier at random. Shows what learning adds."""

    # Read by the progress bar: this agent always explores.
    eps_start = eps_end = eps_decay = 1.0
    steps_done = 0

    def act(self, state, greedy=False):
        return torch.empty((1, 1)).uniform_(0.5, 1.5)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run(loaders, epochs, **kwargs):
    train, val, test = loaders
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return run_experiment(
            train, val, num_epochs=epochs, model_name="simple_cnn", early_stopping_patience=10,
            save_plots=False, test_loader=test, **kwargs,
        )


def train_agent(name, episodes, epochs):
    seed_everything(1)
    loaders = load_data()
    result = {"agent": None, "state_normalizer": None}
    log, start = [], time.time()
    # Four episodes per call: PPO updates once per call, DQN after every epoch.
    for first in range(0, episodes, 4):
        result = run(
            loaders, epochs, num_episodes=4, agent_type=name, ppo_update_frequency=4,
            agent=result["agent"], state_normalizer=result["state_normalizer"],
        )
        log += [
            {"reward": sum(e["reward"]), "val_acc": e["val_acc"][-1], "learning_rate": e["learning_rate"]}
            for e in result["episodes"]
        ]
        done = len(log)
        print(f"{name} {done}/{episodes} reward {np.mean([e['reward'] for e in log[-4:]]):.3f} "
              f"val {np.mean([e['val_acc'] for e in log[-4:]]):.2f}% {time.time() - start:.0f}s", flush=True)
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / f"train_{name}.json").write_text(json.dumps(log))
        torch.save({"agent": result["agent"], "normalizer": result["state_normalizer"]}, OUT / f"{name}.pt")


def test(seeds, epochs, names):
    loaders = load_data()
    runs = {}
    (OUT / "test").mkdir(parents=True, exist_ok=True)
    for name in names:
        if name in SCHEDULES:
            kwargs = {"baseline_scheduler": name}
        elif name == "random":
            saved = torch.load(OUT / "dqn.pt", weights_only=False)
            kwargs = {"agent": RandomAgent(), "state_normalizer": saved["normalizer"], "learn": False}
        else:
            saved = torch.load(OUT / f"{name}.pt", weights_only=False)
            kwargs = {"agent": saved["agent"], "state_normalizer": saved["normalizer"], "learn": False, "agent_type": name}
        runs[name] = []
        for seed in range(100, 100 + seeds):
            seed_everything(seed)
            runs[name] += run(loaders, epochs, num_episodes=1, **kwargs)["episodes"]
        print(name, [round(r["test_acc"], 2) for r in runs[name]], flush=True)
        (OUT / "test" / f"{name}.json").write_text(json.dumps(runs[name]))


def summary():
    files = {name: OUT / "test" / f"{name}.json" for name in SCHEDULES + POLICIES}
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
    parser.add_argument("--agent", choices=["ppo", "dqn"], default="ppo")
    parser.add_argument("--episodes", type=int, default=60)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--only", nargs="+", choices=SCHEDULES + POLICIES, default=SCHEDULES + POLICIES,
                        help="schedules to test, to split the work between processes")
    args = parser.parse_args()
    if args.step == "train":
        train_agent(args.agent, args.episodes, args.epochs)
    elif args.step == "test":
        test(args.seeds, args.epochs, args.only)
    else:
        summary()
