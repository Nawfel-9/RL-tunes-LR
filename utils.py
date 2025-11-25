import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split
import numpy as np


def get_cifar10_loaders(batch_size, num_workers=4, pin_memory=False, prefetch_factor=2, dataset='cifar10'):
    dataset = dataset.lower()
    if dataset not in {'cifar10', 'cifar100'}:
        raise ValueError(f"Unsupported dataset: {dataset}. Choose 'cifar10' or 'cifar100'.")
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    dataset_cls = datasets.CIFAR10 if dataset == 'cifar10' else datasets.CIFAR100
    full_dataset = dataset_cls(root='./data', train=True, download=True, transform=transform)
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

    loader_kwargs = {
        'batch_size': batch_size,
        'num_workers': max(0, num_workers),
        'pin_memory': pin_memory,
        'persistent_workers': num_workers > 0,
    }
    if num_workers > 0 and prefetch_factor is not None:
        loader_kwargs['prefetch_factor'] = max(1, prefetch_factor)

    train_loader = DataLoader(train_dataset, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_kwargs)

    return train_loader, val_loader

def normalize_state(state, num_epochs, device=None):
    state = np.array(state)
    state[0] /= num_epochs  # epoch
    # val_loss, val_accuracy are already in a reasonable range
    state[3] /= 0.1 # lr
    # val_loss_delta, delta_loss are already in a reasonable range
    tensor = torch.FloatTensor(state).unsqueeze(0)
    if device is not None:
        tensor = tensor.to(device)
    return tensor
