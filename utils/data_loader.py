"""Data loading utilities for CIFAR-10/100 datasets."""

import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split


def get_cifar_loaders(batch_size, num_workers=4, pin_memory=False, prefetch_factor=2, dataset='cifar10'):
    """
    Create train and validation data loaders for CIFAR-10 or CIFAR-100.
    
    Args:
        batch_size: Batch size for training
        num_workers: Number of DataLoader worker processes
        pin_memory: Enable pinned memory for faster GPU transfer
        prefetch_factor: Number of batches prefetched by each worker
        dataset: 'cifar10' or 'cifar100'
    
    Returns:
        Tuple of (train_loader, val_loader)
    """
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
