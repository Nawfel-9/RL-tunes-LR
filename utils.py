import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split
import numpy as np

def get_cifar10_loaders(batch_size):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    dataset = datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader

def normalize_state(state, num_epochs):
    state = np.array(state)
    state[0] /= num_epochs  # epoch
    # val_loss, val_accuracy are already in a reasonable range
    state[3] /= 0.1 # lr
    # val_loss_delta, delta_loss are already in a reasonable range
    return torch.FloatTensor(state).unsqueeze(0)
