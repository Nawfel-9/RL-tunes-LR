import argparse
from utils import get_cifar10_loaders
from training_loops import run_rl_experiment, run_baseline_experiment

def main():
    parser = argparse.ArgumentParser(description="RL-tunes-LR: An Adaptive Learning Rate Scheduler")
    parser.add_argument('--experiment', type=str, required=True, choices=['rl', 'steplr', 'cosine', 'plateau', 'all'],
                        help='The type of experiment to run.')
    parser.add_argument('--batch_size', type=int, default=128, help='Batch size for training.')
    parser.add_argument('--num_workers', type=int, default=4, help='Number of DataLoader worker processes.')
    parser.add_argument('--pin_memory', action='store_true', help='Enable pinned memory for faster host-to-device copies.')
    parser.add_argument('--prefetch_factor', type=int, default=2, help='Number of batches prefetched by each worker.')
    parser.add_argument('--num_epochs', type=int, default=50, help='Number of epochs per training run.')
    parser.add_argument('--num_episodes', type=int, default=20, help='Number of meta-learning episodes for RL agent.')
    parser.add_argument('--model', type=str, default='simple_cnn', choices=['simple_cnn', 'resnet18', 'resnet50'], help='Model architecture to use.')
    parser.add_argument('--dataset', type=str, default='cifar10', choices=['cifar10', 'cifar100'], help='Dataset to train on.')

    args = parser.parse_args()

    # Get data loaders
    train_loader, val_loader = get_cifar10_loaders(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory,
        prefetch_factor=args.prefetch_factor,
        dataset=args.dataset
    )

    num_classes = 100 if args.dataset == 'cifar100' else 10

    if args.experiment == 'rl':
        run_rl_experiment(
            train_loader,
            val_loader,
            num_episodes=args.num_episodes,
            num_epochs=args.num_epochs,
            model_name=args.model,
            num_classes=num_classes
        )
    elif args.experiment == 'all':
        baseline_order = ['steplr', 'cosine', 'plateau']
        for scheduler in baseline_order:
            print(f"\n=== Running {scheduler} baseline ===")
            run_baseline_experiment(
                train_loader,
                val_loader,
                scheduler_type=scheduler,
                num_epochs=args.num_epochs,
                model_name=args.model,
                num_classes=num_classes
            )

        print("\n=== Running RL experiment after baselines ===")
        run_rl_experiment(
            train_loader,
            val_loader,
            num_episodes=args.num_episodes,
            num_epochs=args.num_epochs,
            model_name=args.model,
            num_classes=num_classes
        )
    else:
        run_baseline_experiment(
            train_loader,
            val_loader,
            scheduler_type=args.experiment,
            num_epochs=args.num_epochs,
            model_name=args.model,
            num_classes=num_classes
        )

if __name__ == '__main__':
    main()
