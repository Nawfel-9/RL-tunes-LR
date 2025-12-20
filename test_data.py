"""Test script for data loading functionality."""

import torch
from utils import get_cifar_loaders


def test_data_loading():
    print("--- Running Test 1: Data Loading ---")
    try:
        train_loader, val_loader = get_cifar_loaders(batch_size=4)

        # Check train loader
        train_inputs, train_labels = next(iter(train_loader))
        print(f"Train batch inputs shape: {train_inputs.shape}") # Expected: [4, 3, 32, 32]
        print(f"Train batch labels shape: {train_labels.shape}") # Expected: [4]
        assert list(train_inputs.shape) == [4, 3, 32, 32]
        assert list(train_labels.shape) == [4]

        # Check val loader
        val_inputs, val_labels = next(iter(val_loader))
        print(f"Validation batch inputs shape: {val_inputs.shape}")
        print(f"Validation batch labels shape: {val_labels.shape}")
        assert list(val_inputs.shape) == [4, 3, 32, 32]
        assert list(val_labels.shape) == [4]

        print("\n[SUCCESS] Data loaders created and produce batches of the correct shape.")
    except Exception as e:
        print(f"\n[FAILURE] Data loading test failed: {e}")

if __name__ == "__main__":
    test_data_loading()
