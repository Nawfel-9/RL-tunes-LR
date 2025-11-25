import argparse
from utils import get_cifar10_loaders
from training_loops import run_rl_experiment, run_baseline_experiment

def main():
    parser = argparse.ArgumentParser(description="RL-tunes-LR: An Adaptive Learning Rate Scheduler")
    parser.add_argument('--experiment', type=str, required=True, choices=['rl', 'steplr', 'cosine', 'plateau'],
                        help='The type of experiment to run.')
    parser.add_argument('--batch_size', type=int, default=128, help='Batch size for training.')
    parser.add_argument('--num_epochs', type=int, default=50, help='Number of epochs per training run.')
    parser.add_argument('--num_episodes', type=int, default=20, help='Number of meta-learning episodes for RL agent.')

    args = parser.parse_args()

    # Get data loaders
    train_loader, val_loader = get_cifar10_loaders(args.batch_size)

    if args.experiment == 'rl':
        run_rl_experiment(train_loader, val_loader, num_episodes=args.num_episodes, num_epochs=args.num_epochs)
    else:
        run_baseline_experiment(train_loader, val_loader, scheduler_type=args.experiment, num_epochs=args.num_epochs)

if __name__ == '__main__':
    main()
