from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm.auto import tqdm

from cnn_model import SimpleCNN
from resnet18_model import ResNet18Classifier
from resnet50_model import ResNet50Classifier
from rl_agent import RLAgent
from utils import normalize_state

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
torch.backends.cudnn.benchmark = True
RESULTS_DIR = Path('results')
RESULTS_DIR.mkdir(exist_ok=True)
WEIGHT_DECAY = 1e-4
LABEL_SMOOTHING = 0.1


def save_metric_plot(x_axis, series, labels, title, ylabel, file_name):
    plt.figure()
    for values, label in zip(series, labels):
        plt.plot(x_axis, values, label=label)
    plt.xlabel('Epoch')
    plt.ylabel(ylabel)
    plt.title(title)
    if len(labels) > 1:
        plt.legend()
    plt.grid(True, linestyle='--', alpha=0.3)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / file_name)
    plt.close()


def build_model(model_name, num_classes):
    if model_name == 'resnet18':
        return ResNet18Classifier(num_classes=num_classes)
    if model_name == 'resnet50':
        return ResNet50Classifier(num_classes=num_classes)
    return SimpleCNN(num_classes=num_classes)

# --- Standard Training and Evaluation Functions ---

def train_epoch(model, loader, optimizer, criterion):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    for i, (inputs, labels) in enumerate(loader):
        inputs = inputs.to(DEVICE, non_blocking=True)
        labels = labels.to(DEVICE, non_blocking=True)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    epoch_loss = running_loss / len(loader)
    epoch_acc = 100. * correct / total
    return epoch_loss, epoch_acc

def evaluate_epoch(model, loader, criterion):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, labels in loader:
            inputs = inputs.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

    epoch_loss = running_loss / len(loader)
    epoch_acc = 100. * correct / total
    return epoch_loss, epoch_acc

# --- Helper functions for RL loop ---

def set_learning_rate(optimizer, lr):
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr

def calculate_reward(prev_val_loss, current_val_loss, prev_train_loss, current_train_loss):
    val_improve = (prev_val_loss - current_val_loss) / max(prev_val_loss, 1e-9)
    train_improve = (prev_train_loss - current_train_loss) / max(prev_train_loss, 1e-9)
    gap = abs(current_train_loss - current_val_loss)
    reward = 0.6 * val_improve + 0.1 * train_improve - 0.3 * gap
    return np.clip(reward, -1.0, 1.0)

def reset_weights(m):
    if isinstance(m, (nn.Conv2d, nn.Linear)):
        m.reset_parameters()
    elif isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
        m.reset_running_stats()
        if m.affine:
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

# --- Main RL Training Loop ---

def run_rl_experiment(train_loader, val_loader, num_episodes, num_epochs, model_name='simple_cnn', num_classes=10):
    state_dim = 6
    action_dim = 3
    action_map = {0: 0.8, 1: 1.0, 2: 1.2}
    base_lr = 1e-3

    cnn = build_model(model_name, num_classes).to(DEVICE)
    agent = RLAgent(state_dim, action_dim, device=DEVICE)
    optimizer = optim.Adam(cnn.parameters(), lr=base_lr, weight_decay=WEIGHT_DECAY)
    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING).to(DEVICE)

    for episode in range(num_episodes):
        print(f'using : {model_name} model')
        print(f'\n--- Starting Episode {episode + 1}/{num_episodes} ---')
        cnn.apply(reset_weights)
        current_lr = base_lr

        # Initial state
        prev_val_loss, prev_train_loss = 1.0, 1.0
        val_loss, val_acc = evaluate_epoch(cnn, val_loader, criterion)
        state_raw = [0, val_loss, val_acc, current_lr, 0, 0]
        state = normalize_state(state_raw, num_epochs, device=DEVICE)
        train_losses, val_losses, val_accs, rewards = [], [], [], []

        progress_bar = tqdm(range(num_epochs), desc=f'Episode {episode + 1}/{num_episodes}', leave=False)
        for epoch in progress_bar:
            # 1. Agent selects LR multiplier
            action_tensor = agent.act(state)
            action = action_tensor.item()
            multiplier = action_map[action]

            # 2. Apply action to optimizer
            new_lr = np.clip(current_lr * multiplier, 1e-6, 1e-2)
            set_learning_rate(optimizer, new_lr)

            # 3. Train CNN for one epoch
            train_loss, train_acc = train_epoch(cnn, train_loader, optimizer, criterion)
            val_loss, val_acc = evaluate_epoch(cnn, val_loader, criterion)

            # 4. Calculate reward & next_state
            reward_val = calculate_reward(prev_val_loss, val_loss, prev_train_loss, train_loss)
            reward = torch.tensor([reward_val], dtype=torch.float, device=DEVICE)

            val_loss_delta = prev_val_loss - val_loss
            delta_loss = train_loss - val_loss
            next_state_raw = [epoch + 1, val_loss, val_acc, new_lr, val_loss_delta, delta_loss]
            next_state = normalize_state(next_state_raw, num_epochs, device=DEVICE)

            # 5. Store experience and learn
            agent.memory.push(state, action_tensor, reward, next_state)
            agent.learn()

            # Update state and trackers
            state = next_state
            current_lr = new_lr
            prev_val_loss = val_loss
            prev_train_loss = train_loss
            train_losses.append(train_loss)
            val_losses.append(val_loss)
            val_accs.append(val_acc)
            rewards.append(reward_val)

            progress_bar.set_postfix({
                'epoch': f'{epoch + 1:02d}/{num_epochs}',
                'lr': f'{new_lr:.2e}',
                'train_loss': f'{train_loss:.3f}',
                'val_loss': f'{val_loss:.3f}',
                'val_acc': f'{val_acc:.2f}%',
                'reward': f'{reward_val:.3f}'
            })

        progress_bar.close()

        epoch_axis = list(range(1, len(train_losses) + 1))
        episode_tag = f'rl_{model_name}_episode{episode + 1}'
        save_metric_plot(
            epoch_axis,
            [train_losses, val_losses],
            ['Train Loss', 'Val Loss'],
            f'RL {model_name} Episode {episode + 1} Loss',
            'Loss',
            f'{episode_tag}_loss.png'
        )
        save_metric_plot(
            epoch_axis,
            [val_accs],
            ['Val Accuracy'],
            f'RL {model_name} Episode {episode + 1} Validation Accuracy',
            'Accuracy (%)',
            f'{episode_tag}_val_accuracy.png'
        )
        save_metric_plot(
            epoch_axis,
            [rewards],
            ['Reward'],
            f'RL {model_name} Episode {episode + 1} Reward',
            'Reward',
            f'{episode_tag}_reward.png'
        )

        # Update target network every episode
        agent.update_target_net()

# --- Baseline Training Loop ---

def run_baseline_experiment(train_loader, val_loader, scheduler_type, num_epochs, model_name='simple_cnn', num_classes=10):
    print(f'using : {model_name} model')
    print(f'\n--- Running Baseline: {scheduler_type} ---')
    cnn = build_model(model_name, num_classes).to(DEVICE)
    optimizer = optim.Adam(cnn.parameters(), lr=1e-3, weight_decay=WEIGHT_DECAY)
    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING).to(DEVICE)

    if scheduler_type == 'steplr':
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
    elif scheduler_type == 'cosine':
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    elif scheduler_type == 'plateau':
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=5, factor=0.5)
    else:
        scheduler = None

    train_losses, val_losses, val_accs = [], [], []
    progress_bar = tqdm(range(num_epochs), desc=f'Baseline {scheduler_type}', leave=False)
    for epoch in progress_bar:
        current_lr = optimizer.param_groups[0]['lr']
        train_loss, train_acc = train_epoch(cnn, train_loader, optimizer, criterion)
        val_loss, val_acc = evaluate_epoch(cnn, val_loader, criterion)
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        val_accs.append(val_acc)

        if scheduler_type == 'plateau':
            scheduler.step(val_loss)
        elif scheduler is not None:
            scheduler.step()

        progress_bar.set_postfix({
            'epoch': f'{epoch + 1:02d}/{num_epochs}',
            'lr': f'{current_lr:.2e}',
            'train_loss': f'{train_loss:.3f}',
            'val_loss': f'{val_loss:.3f}',
            'val_acc': f'{val_acc:.2f}%'
        })

    progress_bar.close()

    epoch_axis = list(range(1, len(train_losses) + 1))
    baseline_tag = f'baseline_{scheduler_type}_{model_name}'
    save_metric_plot(
        epoch_axis,
        [train_losses, val_losses],
        ['Train Loss', 'Val Loss'],
        f'Baseline {scheduler_type} {model_name} Loss',
        'Loss',
        f'{baseline_tag}_loss.png'
    )
    save_metric_plot(
        epoch_axis,
        [val_accs],
        ['Val Accuracy'],
        f'Baseline {scheduler_type} {model_name} Validation Accuracy',
        'Accuracy (%)',
        f'{baseline_tag}_val_accuracy.png'
    )
