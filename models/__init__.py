"""
CNN model architectures for CIFAR-10/100 classification.

This package contains:
- SimpleCNN: Lightweight 2-layer CNN
- ResNet18: ResNet-18 architecture
- ResNet50: ResNet-50 architecture
"""

from .cnn_model import SimpleCNN
from .resnet18_model import ResNet18Classifier
from .resnet50_model import ResNet50Classifier


def build_model(model_name, num_classes):
    """
    Factory function to build CNN models.
    
    Args:
        model_name: 'simple_cnn', 'resnet18', or 'resnet50'
        num_classes: Number of output classes (10 for CIFAR-10, 100 for CIFAR-100)
    
    Returns:
        PyTorch model instance
    """
    if model_name == 'resnet18':
        return ResNet18Classifier(num_classes=num_classes)
    if model_name == 'resnet50':
        return ResNet50Classifier(num_classes=num_classes)
    return SimpleCNN(num_classes=num_classes)


__all__ = [
    'SimpleCNN',
    'ResNet18Classifier',
    'ResNet50Classifier',
    'build_model'
]
