import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

from cnn_model import SimpleCNN
from resnet18_model import ResNet18Classifier
from resnet50_model import ResNet50Classifier
from rl_agent import RLAgent
from utils import normalize_state

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
torch.backends.cudnn.benchmark = True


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
    if isinstance(m, nn.Conv2d) or isinstance(m, nn.Linear):
        m.reset_parameters()

# --- Main RL Training Loop ---

def run_rl_experiment(train_loader, val_loader, num_episodes, num_epochs, model_name='simple_cnn', num_classes=10):
    state_dim = 6
    action_dim = 3
    action_map = {0: 0.8, 1: 1.0, 2: 1.2}
    base_lr = 1e-3

    cnn = build_model(model_name, num_classes).to(DEVICE)
    agent = RLAgent(state_dim, action_dim, device=DEVICE)
    optimizer = optim.Adam(cnn.parameters(), lr=base_lr)
    criterion = nn.CrossEntropyLoss().to(DEVICE)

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

        for epoch in range(num_epochs):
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

            print(f'Epoch {epoch+1:02d}: LR={new_lr:.6f} | Train Loss: {train_loss:.3f} | Val Loss: {val_loss:.3f} | Val Acc: {val_acc:.2f}% | Reward: {reward_val:.3f}')

        # Update target network every episode
        agent.update_target_net()

# --- Baseline Training Loop ---

def run_baseline_experiment(train_loader, val_loader, scheduler_type, num_epochs, model_name='simple_cnn', num_classes=10):
    print(f'using : {model_name} model')
    print(f'\n--- Running Baseline: {scheduler_type} ---')
    cnn = build_model(model_name, num_classes).to(DEVICE)
    optimizer = optim.Adam(cnn.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss().to(DEVICE)

    if scheduler_type == 'steplr':
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
    elif scheduler_type == 'cosine':
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    elif scheduler_type == 'plateau':
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=5, factor=0.5)
    else:
        scheduler = None

    for epoch in range(num_epochs):
        current_lr = optimizer.param_groups[0]['lr']
        train_loss, train_acc = train_epoch(cnn, train_loader, optimizer, criterion)
        val_loss, val_acc = evaluate_epoch(cnn, val_loader, criterion)

        if scheduler_type == 'plateau':
            scheduler.step(val_loss)
        elif scheduler is not None:
            scheduler.step()

        print(f'Epoch {epoch+1:02d}: LR={current_lr:.6f} | Train Loss: {train_loss:.3f} | Val Loss: {val_loss:.3f} | Val Acc: {val_acc:.2f}%')
