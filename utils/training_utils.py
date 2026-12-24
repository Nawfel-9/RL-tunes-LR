"""Training utilities for CNN models."""

import torch
import torch.nn as nn


def train_epoch(model, loader, optimizer, criterion, device):
    """
    Train model for one epoch.
    
    Args:
        model: PyTorch model
        loader: DataLoader for training data
        optimizer: Optimizer instance
        criterion: Loss function
        device: Device to use (CPU/GPU)
    
    Returns:
        Tuple of (average_loss, accuracy)
    """
    model.train()
    # Summed on the device: reading them after every batch would stall the GPU
    running_loss = torch.zeros((), device=device)
    correct = torch.zeros((), dtype=torch.long, device=device)
    total = 0
    
    for inputs, labels in loader:
        inputs = inputs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.detach()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum()

    epoch_loss = running_loss.item() / len(loader)
    epoch_acc = 100. * correct.item() / total
    return epoch_loss, epoch_acc


def evaluate_epoch(model, loader, criterion, device):
    """
    Evaluate model on validation set.
    
    Args:
        model: PyTorch model
        loader: DataLoader for validation data
        criterion: Loss function
        device: Device to use (CPU/GPU)
    
    Returns:
        Tuple of (average_loss, accuracy)
    """
    model.eval()
    # Summed on the device: reading them after every batch would stall the GPU
    running_loss = torch.zeros((), device=device)
    correct = torch.zeros((), dtype=torch.long, device=device)
    total = 0
    
    with torch.no_grad():
        for inputs, labels in loader:
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            running_loss += loss.detach()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum()

    epoch_loss = running_loss.item() / len(loader)
    epoch_acc = 100. * correct.item() / total
    return epoch_loss, epoch_acc


def set_learning_rate(optimizer, lr):
    """
    Manually set learning rate for all parameter groups.
    
    Args:
        optimizer: Optimizer instance
        lr: New learning rate value
    """
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr


def reset_weights(module):
    """
    Reset model weights to random initialization.
    Recursively resets Conv2d, Linear, and BatchNorm layers.
    
    Args:
        module: PyTorch module to reset
    """
    if isinstance(module, (nn.Conv2d, nn.Linear)):
        module.reset_parameters()
    elif isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d)):
        module.reset_running_stats()
        if module.affine:
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)
