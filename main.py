"""Trains an image classifier while an agent or a standard schedule chooses the learning rate.

    python main.py ppo --network simple_cnn --episodes 20 --epochs 20
    python main.py cosine --epochs 100
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from agents import AGENTS
from cifar import load_data
from environment import STATE_SIZE
from networks import NETWORKS
from policies import SCHEDULES, AgentPolicy, Schedule
from training import DEVICE, run_episode

RESULTS = Path(__file__).resolve().parent / "results"


def save_plot(history, title, path):
    figure, (losses, accuracies, rate) = plt.subplots(1, 3, figsize=(15, 4), layout="tight")
    epochs = range(1, len(history["val_loss"]) + 1)
    for axes, name in ((losses, "loss"), (accuracies, "acc")):
        axes.plot(epochs, history[f"train_{name}"], label="Training")
        axes.plot(epochs, history[f"val_{name}"], label="Validation")
        axes.legend()
    losses.set_title("Loss")
    accuracies.set_title("Accuracy (%)")
    rate.semilogy(epochs, history["learning_rate"])
    rate.set_title("Learning rate")
    figure.suptitle(title)
    path.parent.mkdir(exist_ok=True)
    figure.savefig(path)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("policy", choices=[*AGENTS, *SCHEDULES], help="who chooses the learning rate")
    parser.add_argument("--network", choices=NETWORKS, default="simple_cnn")
    parser.add_argument("--dataset", choices=["cifar10", "cifar100"], default="cifar10")
    parser.add_argument("--episodes", type=int, default=50, help="training runs from which an agent learns")
    parser.add_argument("--epochs", type=int, default=20, help="maximum length of a run")
    parser.add_argument("--patience", type=int, default=10, help="epochs without progress before a run stops")
    parser.add_argument("--accuracy-target", type=float, help="validation accuracy (%%) that ends a run")
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()

    loaders = load_data(DEVICE, args.dataset, args.batch_size)
    if args.policy in AGENTS:
        policy, episodes = AgentPolicy(AGENTS[args.policy](STATE_SIZE, DEVICE)), args.episodes
    else:
        policy, episodes = Schedule(args.policy), 1  # a schedule has nothing to learn

    for episode in range(1, episodes + 1):
        history = run_episode(
            policy, loaders, args.epochs, args.network, 10 if args.dataset == "cifar10" else 100,
            args.patience, args.accuracy_target,
        )
        print(f"Run {episode}/{episodes}: {len(history['val_loss'])} epochs, "
              f"validation {history['val_acc'][-1]:.2f}%, test {history['test_acc']:.2f}%, "
              f"final learning rate {history['learning_rate'][-1]:.1e}, reward {sum(history['reward']):.3f}", flush=True)
        if episode % 10 == 0 or episode == episodes:
            name = f"{args.policy}_{args.network}_{episode}"
            save_plot(history, f"{args.policy}, {args.network}, run {episode}", RESULTS / f"{name}.png")


if __name__ == "__main__":
    main()
