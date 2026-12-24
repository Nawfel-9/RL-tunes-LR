"""The image classifiers whose learning rate is adjusted."""
from torch import nn
from torchvision import models


class SimpleCNN(nn.Sequential):
    """Two convolutions, for quick experiments on images of 32 x 32 pixels."""

    def __init__(self, num_classes):
        super().__init__(
            nn.Conv2d(3, 32, kernel_size=3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, 256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )


def resnet(build, dropout, num_classes):
    model = build(weights=None)
    model.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(model.fc.in_features, num_classes))
    return model


NETWORKS = {
    "simple_cnn": SimpleCNN,
    "resnet18": lambda num_classes: resnet(models.resnet18, 0.3, num_classes),
    "resnet50": lambda num_classes: resnet(models.resnet50, 0.2, num_classes),
}
