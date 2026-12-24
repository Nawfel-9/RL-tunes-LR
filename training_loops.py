"""Main training loops for RL-based learning rate scheduling."""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm.auto import tqdm

from agents import RLAgent, PPOAgent
from models import build_model
from utils import (
    ActionHistory,
    RunningNormalizer,
    build_state_vector,
    calculate_reward_v2,
    calculate_reward_legacy,
    train_epoch,
    evaluate_epoch,
    set_learning_rate,
    reset_weights,
    save_metric_plot
)

# Global constants
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
torch.backends.cudnn.benchmark = True
WEIGHT_DECAY = 1e-4
LABEL_SMOOTHING = 0.1

# --- Unified Training Loop ---

def run_experiment(
    train_loader, 
    val_loader, 
    num_episodes, 
    num_epochs, 
    model_name='simple_cnn', 
    num_classes=10,
    agent_type='dqn',
    baseline_scheduler=None,  # 'constant', 'steplr', 'cosine', 'plateau', or None for RL
    use_action_history=True,
    use_new_reward=True,
    early_stopping_patience=10,
    ppo_update_frequency=4,
    accuracy_target=None,  # If set, the run ends when val_acc >= this threshold
    agent=None,
    state_normalizer=None,
    learn=True,
    save_plots=True,
    test_loader=None
):
    """
    Unified training loop supporting RL agents and baseline schedulers.
    
    Args:
        train_loader: DataLoader for training data
        val_loader: DataLoader for validation data
        baseline_scheduler: If specified, uses baseline scheduler instead of RL agent
        num_episodes: Number of meta-learning episodes
        num_epochs: Maximum epochs per episode
        model_name: CNN architecture ('simple_cnn', 'resnet18', 'resnet50')
        num_classes: Number of output classes (10 for CIFAR-10, 100 for CIFAR-100)
        agent_type: 'dqn' or 'ppo' (only used if baseline_scheduler is None)
        use_action_history: Whether to include action history in state (RL only)
        use_new_reward: Whether to use new log-based reward (v2) (RL only)
        early_stopping_patience: Stop episode if no improvement for N epochs
        ppo_update_frequency: Update PPO every N episodes (RL only)
        accuracy_target: Optional validation accuracy (%) that ends a run early.
            Leave it unset to compare final accuracies between schedulers.
        agent, state_normalizer: Continue with an existing agent instead of a new one (RL only)
        learn: Set to False to test an agent: no exploration, no updates (RL only)
        save_plots: Write plots to results/
        test_loader: If given, the CNN is also scored on this data at the end of each run

    Returns:
        dict with 'agent', 'state_normalizer' and 'episodes', a list with the
        per-epoch history of each run (and 'test_acc' if test_loader is given).
    """
    # Check if using baseline or RL
    is_baseline = baseline_scheduler is not None
    
    # Determine state dimension based on action history (RL only)
    if not is_baseline:
        base_state_dim = 7
        action_history_5_dim = 5 if use_action_history else 0
        action_history_10_dim = 10 if use_action_history else 0
        state_dim = base_state_dim + action_history_5_dim + action_history_10_dim
    
    target_label = 'none' if accuracy_target is None else f'{accuracy_target}%'

    # Print experiment header
    print(f"\n{'='*80}")
    if is_baseline:
        print(f"BASELINE EXPERIMENT: {baseline_scheduler.upper()} | Model: {model_name}")
        print(f"Early Stopping: {early_stopping_patience} epochs | Accuracy Target: {target_label}")
    else:
        print(f"RL EXPERIMENT: {agent_type.upper()} | Model: {model_name} | State Dim: {state_dim}")
        print(f"Action History: {use_action_history} | New Reward: {use_new_reward}")
        print(f"Early Stopping: {early_stopping_patience} epochs | Accuracy Target: {target_label} | Episodes: {num_episodes}")
    print(f"{'='*80}\n")
    
    base_lr = 1e-3
    
    # Initialize agent (RL only)
    history = []
    ppo_episodes_collected = 0
    
    if not is_baseline and agent is None:
        if agent_type.lower() == 'ppo':
            agent = PPOAgent(
                state_dim=state_dim,
                action_dim=1,
                hidden_dim=64,
                lr=5e-4,
                gamma=0.99,
                gae_lambda=0.95,
                clip_epsilon=0.2,
                value_coef=0.5,
                entropy_coef=0.05,
                max_grad_norm=0.5,
                ppo_epochs=10,
                batch_size=64,
                device=DEVICE
            )
        else:  # DQN
            agent = RLAgent(
                state_dim=state_dim,
                action_dim=1,
                replay_capacity=10000,
                batch_size=128,
                gamma=0.99,
                eps_start=0.9,
                eps_end=0.05,
                eps_decay=1000,
                device=DEVICE,
                continuous=True
            )
        
    if not is_baseline and state_normalizer is None:
        state_normalizer = RunningNormalizer(state_dim)
    
    # Baselines only need 1 episode (deterministic), RL needs multiple episodes to learn
    episodes_to_run = 1 if is_baseline else num_episodes
    
    for episode in range(episodes_to_run):
        print(f'\n{"─"*80}')
        if is_baseline:
            print(f'TRAINING RUN | Scheduler: {baseline_scheduler.upper()} | Model: {model_name}')
        else:
            print(f'EPISODE {episode + 1}/{episodes_to_run} | Agent: {agent_type.upper()} | Model: {model_name}')
        print(f'{"─"*80}')
        
        # Reset CNN and optimizer for each episode
        cnn = build_model(model_name, num_classes).to(DEVICE)
        cnn.apply(reset_weights)
        optimizer = optim.Adam(cnn.parameters(), lr=base_lr, weight_decay=WEIGHT_DECAY)
        criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING).to(DEVICE)
        current_lr = base_lr
        
        # Initialize scheduler (baseline only)
        scheduler = None
        if is_baseline:
            if baseline_scheduler == 'steplr':
                scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
            elif baseline_scheduler == 'cosine':
                scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
            elif baseline_scheduler == 'plateau':
                scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=5, factor=0.5)
        
        # Initialize action history for this episode (RL only)
        action_hist_5 = None
        action_hist_10 = None
        if not is_baseline:
            action_hist_5 = ActionHistory(max_len=5)
            action_hist_10 = ActionHistory(max_len=10)
        
        # Initial state
        val_loss, val_acc = evaluate_epoch(cnn, val_loader, criterion, DEVICE)
        
        # Loss history for reward calculation
        val_loss_history = [val_loss]
        train_loss_history = [val_loss]  # Bootstrap with val_loss
        
        # Build initial state (RL only)
        state = None
        if not is_baseline:
            action_hist_5.push(1.0)  # Initialize with neutral multiplier
            action_hist_10.push(1.0)
            
            state_raw = build_state_vector(
                epoch=0,
                val_loss=val_loss,
                val_acc=val_acc,
                train_acc=val_acc,  # Bootstrap
                current_lr=current_lr,
                val_loss_delta=0.0,
                train_val_gap=0.0,
                action_history_5=action_hist_5.get_features(5) if use_action_history else None,
                action_history_10=action_hist_10.get_features(10) if use_action_history else None,
                normalize=False,
                normalizer=None,
                num_epochs=num_epochs
            )
            
            # Update normalizer and get normalized state
            if learn:
                state_normalizer.update(state_raw)
            state_normalized = state_normalizer.normalize(state_raw)
            state = torch.FloatTensor(state_normalized).unsqueeze(0).to(DEVICE)
        
        train_losses, val_losses, rewards, learning_rates = [], [], [], []
        train_accs, val_accs = [], []
        
        # Early stopping tracking
        best_val_loss = val_loss
        patience_counter = 0
        
        if is_baseline:
            progress_bar = tqdm(range(num_epochs), desc=f'{baseline_scheduler.upper()}', leave=False)
        else:
            progress_bar = tqdm(range(num_epochs), desc=f'Episode {episode + 1}/{episodes_to_run}', leave=False)
        
        for epoch in progress_bar:
            # 1. Get action (LR multiplier from agent OR baseline scheduler)
            if is_baseline:
                # Baseline: no action selection, just track current LR
                action_value = 1.0  # Dummy value
                log_prob = None
                value = None
            elif agent_type.lower() == 'ppo':
                action_tensor, log_prob, value = agent.act(state, deterministic=not learn)
                action_value = action_tensor.item()
            else:  # DQN
                action_tensor = agent.act(state, greedy=not learn)
                action_value = action_tensor.item()
                log_prob = None
                value = None
            
            # Store action in history (RL only)
            if not is_baseline:
                action_hist_5.push(action_value)
                action_hist_10.push(action_value)
            
            # 2. Apply action to optimizer OR let scheduler control LR
            if is_baseline:
                # Scheduler controls LR - no manual adjustment
                pass
            else:
                # RL: Apply action multiplier (no LR clipping per user request)
                new_lr = current_lr * action_value
                new_lr = max(new_lr, 1e-8)  # Only prevent numerical underflow
                set_learning_rate(optimizer, new_lr)
            
            # 3. Train CNN for one epoch
            train_loss, train_acc = train_epoch(cnn, train_loader, optimizer, criterion, DEVICE)
            val_loss, val_acc = evaluate_epoch(cnn, val_loader, criterion, DEVICE)
            
            # Update loss history
            train_loss_history.append(train_loss)
            val_loss_history.append(val_loss)
            
            # Update current LR after step (for baseline scheduler)
            current_lr = optimizer.param_groups[0]['lr']
            
            # 4. Calculate reward and build next state (RL only)
            reward_val = 0.0
            next_state = None
            
            if not is_baseline:
                if use_new_reward:
                    reward_val = calculate_reward_v2(
                        val_loss_history=val_loss_history,
                        train_loss_history=train_loss_history,
                        lookback=5,
                        val_weight=0.8,
                        train_weight=0.1,
                        gap_weight=0.2,
                        gap_tolerance=0.05,
                        val_deadband=0.01
                    )
                else:
                    # Legacy reward (for compatibility testing)
                    if len(val_loss_history) >= 2:
                        prev_val = val_loss_history[-2]
                        prev_train = train_loss_history[-2]
                        reward_val = calculate_reward_legacy(prev_val, val_loss, prev_train, train_loss)
                    else:
                        reward_val = 0.0
                
                # Build next state
                val_loss_delta = val_loss_history[-2] - val_loss if len(val_loss_history) >= 2 else 0.0
                train_val_gap = train_loss - val_loss
                
                next_state_raw = build_state_vector(
                    epoch=epoch + 1,
                    val_loss=val_loss,
                    val_acc=val_acc,
                    train_acc=train_acc,
                    current_lr=current_lr,
                    val_loss_delta=val_loss_delta,
                    train_val_gap=train_val_gap,
                    action_history_5=action_hist_5.get_features(5) if use_action_history else None,
                    action_history_10=action_hist_10.get_features(10) if use_action_history else None,
                    normalize=False,
                    normalizer=None,
                    num_epochs=num_epochs
                )
                
                if learn:
                    state_normalizer.update(next_state_raw)
                next_state_normalized = state_normalizer.normalize(next_state_raw)
                next_state = torch.FloatTensor(next_state_normalized).unsqueeze(0).to(DEVICE)
            
            # 5. Determine if done (early stopping, accuracy target, or last epoch)
            done = False
            termination_reason = None
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
            else:
                patience_counter += 1
            
            # Check accuracy target (terminal state with bonus reward)
            if accuracy_target is not None and val_acc >= accuracy_target:
                done = True
                termination_reason = 'accuracy_target'
                # Bonus reward for reaching target accuracy (RL only)
                if not is_baseline:
                    accuracy_bonus = 1.0  # Fixed bonus for achieving target
                    reward_val += accuracy_bonus
            elif patience_counter >= early_stopping_patience:
                done = True
                termination_reason = 'patience_exhausted'
            elif epoch == num_epochs - 1:
                done = True
                termination_reason = 'max_epochs'
            
            # 6. Store experience and learn (RL only)
            if not is_baseline:
                reward_tensor = torch.tensor([reward_val], dtype=torch.float, device=DEVICE)
                
                if not learn:
                    pass
                elif agent_type.lower() == 'ppo':
                    agent.observe(state, action_tensor, reward_val, next_state, done, log_prob, value)
                else:  # DQN
                    agent.memory.push(state, action_tensor, reward_tensor, next_state if not done else None)
                    agent.learn()
                
                # Update state
                state = next_state
            
            # 7. Step baseline scheduler (if applicable)
            if is_baseline and scheduler is not None:
                if baseline_scheduler == 'plateau':
                    scheduler.step(val_loss)
                else:
                    scheduler.step()
            
            # Update trackers
            train_losses.append(train_loss)
            val_losses.append(val_loss)
            train_accs.append(train_acc)
            val_accs.append(val_acc)
            rewards.append(reward_val)
            learning_rates.append(current_lr)
            
            # Enhanced progress bar
            if is_baseline:
                postfix_dict = {
                    'ep': f'{epoch + 1:02d}/{num_epochs}',
                    'lr': f'{current_lr:.2e}',
                    't_loss': f'{train_loss:.3f}',
                    'v_loss': f'{val_loss:.3f}',
                    'v_acc': f'{val_acc:.2f}%'
                }
            else:
                postfix_dict = {
                    'ep': f'{epoch + 1:02d}/{num_epochs}',
                    'lr': f'{current_lr:.2e}',
                    'act': f'{action_value:.3f}',
                    't_loss': f'{train_loss:.3f}',
                    'v_loss': f'{val_loss:.3f}',
                    'v_acc': f'{val_acc:.2f}%',
                    'reward': f'{reward_val:.3f}'
                }
                
                if agent_type.lower() == 'ppo':
                    postfix_dict['std'] = f'{agent.get_current_std():.3f}'
                else:
                    eps = agent.eps_end + (agent.eps_start - agent.eps_end) * np.exp(-agent.steps_done / agent.eps_decay)
                    postfix_dict['eps'] = f'{eps:.3f}'
            
            progress_bar.set_postfix(postfix_dict)
            
            # Early stopping
            if done and epoch < num_epochs - 1:
                if termination_reason == 'accuracy_target':
                    print(f"\n  ✓ Target accuracy reached at epoch {epoch + 1} (val_acc={val_acc:.2f}% >= {accuracy_target}%)")
                else:
                    print(f"\n  ✓ Early stopping at epoch {epoch + 1} (patience exhausted)")
                break
        
        progress_bar.close()
        
        # Episode summary
        final_val_acc = val_accs[-1]
        avg_reward = np.mean(rewards) if not is_baseline else 0.0
        total_epochs = len(train_losses)
        
        print(f"\n  Episode Summary:")
        print(f"    • Final Val Acc: {final_val_acc:.2f}% | Best Val Loss: {best_val_loss:.4f}")
        if not is_baseline:
            print(f"    • Avg Reward: {avg_reward:.4f} | Total Epochs: {total_epochs}/{num_epochs}")
        else:
            print(f"    • Total Epochs: {total_epochs}/{num_epochs}")
        print(f"    • Final LR: {learning_rates[-1]:.2e} | LR Range: [{min(learning_rates):.2e}, {max(learning_rates):.2e}]")
        
        # PPO update logic (RL only)
        if not is_baseline and learn and agent_type.lower() == 'ppo':
            ppo_episodes_collected += 1
            if ppo_episodes_collected >= ppo_update_frequency:
                print(f"\n  → PPO Policy Update (collected {ppo_episodes_collected} episodes)")
                metrics = agent.update(next_state=next_state)
                if metrics:
                    print(f"    • Policy Loss: {metrics['policy_loss']:.4f}")
                    print(f"    • Value Loss: {metrics['value_loss']:.4f}")
                    print(f"    • Entropy: {metrics['entropy']:.4f}")
                ppo_episodes_collected = 0
        elif not is_baseline and learn:  # DQN
            agent.update_target_net()
            print(f"  → DQN Target Network Updated")
        
        record = {
            'train_loss': train_losses, 'val_loss': val_losses, 'train_acc': train_accs,
            'val_acc': val_accs, 'reward': rewards, 'learning_rate': learning_rates,
        }
        if test_loader is not None:
            record['test_acc'] = evaluate_epoch(cnn, test_loader, criterion, DEVICE)[1]
        history.append(record)

        # Save plots (baselines always save, RL saves every 10th episode or last episode)
        plot_now = is_baseline or (episode + 1) % 10 == 0 or (episode + 1) == episodes_to_run
        
        if save_plots and plot_now:
            epoch_axis = list(range(1, len(train_losses) + 1))
            
            if is_baseline:
                episode_tag = f'baseline_{baseline_scheduler}_{model_name}'
                title_prefix = f'Baseline {baseline_scheduler.upper()} {model_name}'
            else:
                episode_tag = f'rl_{agent_type}_{model_name}_episode{episode + 1}'
                title_prefix = f'RL {agent_type.upper()} {model_name} Episode {episode + 1}'
            
            # Calculate improvement and gap metrics
            val_acc_improvement = [0] + [val_accs[i] - val_accs[i-1] for i in range(1, len(val_accs))]
            generalization_gap = [train_accs[i] - val_accs[i] for i in range(len(val_accs))]
            
            save_metric_plot(
                epoch_axis,
                [train_losses, val_losses],
                ['Train Loss', 'Val Loss'],
                f'{title_prefix} Loss',
                'Loss',
                f'{episode_tag}_loss.png'
            )
            save_metric_plot(
                epoch_axis,
                [val_accs],
                ['Val Accuracy'],
                f'{title_prefix} Validation Accuracy',
                'Accuracy (%)',
                f'{episode_tag}_val_accuracy.png'
            )
            save_metric_plot(
                epoch_axis,
                [val_acc_improvement],
                ['Val Acc Δ'],
                f'{title_prefix} Validation Accuracy Improvement',
                'Accuracy Change (%)',
                f'{episode_tag}_val_acc_improvement.png'
            )
            save_metric_plot(
                epoch_axis,
                [generalization_gap],
                ['Train-Val Gap'],
                f'{title_prefix} Generalization Gap',
                'Accuracy Gap (%)',
                f'{episode_tag}_generalization_gap.png'
            )
            save_metric_plot(
                epoch_axis,
                [learning_rates],
                ['Learning Rate'],
                f'{title_prefix} LR Schedule',
                'Learning Rate',
                f'{episode_tag}_lr.png'
            )

    
    print(f"\n{'='*80}")
    if is_baseline:
        print(f"BASELINE EXPERIMENT COMPLETED: {baseline_scheduler.upper()}")
    else:
        print(f"RL EXPERIMENT COMPLETED: {agent_type.upper()}")
    print(f"{'='*80}\n")

    return {'agent': agent, 'state_normalizer': state_normalizer, 'episodes': history}
