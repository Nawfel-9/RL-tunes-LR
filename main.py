"""Main entry point for RL-tunes-LR experiments."""

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import argparse
from utils import get_cifar_loaders
from training_loops import run_experiment


def main():
    parser = argparse.ArgumentParser(description="RL-tunes-LR: An Adaptive Learning Rate Scheduler")
    parser.add_argument('--experiment', type=str, required=True, choices=['rl', 'steplr', 'cosine', 'plateau', 'all'],
                        help='The type of experiment to run.')
    parser.add_argument('--agent', type=str, default='dqn', choices=['dqn', 'ppo'],
                        help='RL agent type (for --experiment rl)')
    parser.add_argument('--batch_size', type=int, default=128, help='Batch size for training.')
    parser.add_argument('--num_workers', type=int, default=4, help='Number of DataLoader worker processes.')
    parser.add_argument('--pin_memory', action='store_true', help='Enable pinned memory for faster host-to-device copies.')
    parser.add_argument('--prefetch_factor', type=int, default=2, help='Number of batches prefetched by each worker.')
    parser.add_argument('--num_epochs', type=int, default=100, help='Number of epochs per training run.')
    parser.add_argument('--num_episodes', type=int, default=50, help='Number of meta-learning episodes for RL agent.')
    parser.add_argument('--model', type=str, default='resnet18', choices=['simple_cnn', 'resnet18', 'resnet50'], help='Model architecture to use.')
    parser.add_argument('--dataset', type=str, default='cifar10', choices=['cifar10', 'cifar100'], help='Dataset to train on.')
    parser.add_argument('--no_action_history', action='store_true', help='Disable action history in state (reduces state dim)')
    parser.add_argument('--use_old_reward', action='store_true', help='Use legacy reward function instead of new log-based reward')
    parser.add_argument('--early_stopping_patience', type=int, default=20, help='Early stopping patience (epochs)')
    parser.add_argument('--ppo_update_freq', type=int, default=4, help='PPO update frequency (episodes)')
    parser.add_argument('--accuracy_target', type=float, default=None,
                        help='End a run once validation accuracy (%%) reaches this value (default: off)')

    args = parser.parse_args()

    # Get data loaders
    train_loader, val_loader = get_cifar_loaders(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory,
        prefetch_factor=args.prefetch_factor,
        dataset=args.dataset
    )

    num_classes = 100 if args.dataset == 'cifar100' else 10

    if args.experiment == 'rl':
        run_experiment(
            train_loader,
            val_loader,
            num_episodes=args.num_episodes,
            num_epochs=args.num_epochs,
            model_name=args.model,
            num_classes=num_classes,
            agent_type=args.agent,
            baseline_scheduler=None,  # RL mode
            use_action_history=not args.no_action_history,
            use_new_reward=not args.use_old_reward,
            early_stopping_patience=args.early_stopping_patience,
            ppo_update_frequency=args.ppo_update_freq,
            accuracy_target=args.accuracy_target
        )
    elif args.experiment == 'all':
        baseline_order = ['steplr', 'cosine', 'plateau']
        for scheduler in baseline_order:
            print(f"\n=== Running {scheduler} baseline ===")
            run_experiment(
                train_loader,
                val_loader,
                num_episodes=args.num_episodes,
                num_epochs=args.num_epochs,
                model_name=args.model,
                num_classes=num_classes,
                agent_type='dqn',  # Not used for baseline
                baseline_scheduler=scheduler,  # Baseline mode
                early_stopping_patience=args.early_stopping_patience,
                accuracy_target=args.accuracy_target
            )

        print(f"\n=== Running RL experiment with {args.agent.upper()} after baselines ===")
        run_experiment(
            train_loader,
            val_loader,
            num_episodes=args.num_episodes,
            num_epochs=args.num_epochs,
            model_name=args.model,
            num_classes=num_classes,
            agent_type=args.agent,
            baseline_scheduler=None,  # RL mode
            use_action_history=not args.no_action_history,
            use_new_reward=not args.use_old_reward,
            early_stopping_patience=args.early_stopping_patience,
            ppo_update_frequency=args.ppo_update_freq,
            accuracy_target=args.accuracy_target
        )
    else:
        # Running single baseline experiment
        run_experiment(
            train_loader,
            val_loader,
            num_episodes=args.num_episodes,
            num_epochs=args.num_epochs,
            model_name=args.model,
            num_classes=num_classes,
            agent_type='dqn',  # Not used for baseline
            baseline_scheduler=args.experiment,  # steplr, cosine, or plateau
            early_stopping_patience=args.early_stopping_patience,
            accuracy_target=args.accuracy_target
        )

if __name__ == '__main__':
    main()
