"""CIFAR-10 and CIFAR-100, kept in the memory of the graphics card.

This makes an epoch of a small network much faster than reading the images one by one.
"""
from pathlib import Path

import numpy as np
import torch
from torchvision import datasets

FOLDER = Path(__file__).resolve().parent / "data"
DATASETS = {"cifar10": datasets.CIFAR10, "cifar100": datasets.CIFAR100}


class Batches:
    def __init__(self, images, labels, device, batch_size=128, shuffle=False):
        pixels = torch.as_tensor(images).permute(0, 3, 1, 2).float()
        self.images = pixels.div(255).sub(0.5).div(0.5).to(device)
        self.labels = torch.as_tensor(labels).to(device)
        self.batch_size, self.shuffle = batch_size, shuffle

    def __len__(self):
        return -(-len(self.labels) // self.batch_size)

    def __iter__(self):
        count, device = len(self.labels), self.labels.device
        order = torch.randperm(count, device=device) if self.shuffle else torch.arange(count, device=device)
        for index in order.split(self.batch_size):
            yield self.images[index], self.labels[index]


def load_data(device, name="cifar10", batch_size=128):
    """40,000 images for training, 10,000 for validation and 10,000 for the final score."""
    train = DATASETS[name](FOLDER, train=True, download=True)
    test = DATASETS[name](FOLDER, train=False, download=True)
    order = np.random.default_rng(0).permutation(len(train.data))
    labels = np.array(train.targets)
    learn, check = order[:40000], order[40000:]
    return (
        Batches(train.data[learn], labels[learn], device, batch_size, shuffle=True),
        Batches(train.data[check], labels[check], device, batch_size),
        Batches(test.data, np.array(test.targets), device, batch_size),
    )
