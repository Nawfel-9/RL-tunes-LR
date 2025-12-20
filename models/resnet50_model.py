import torch.nn as nn
from torchvision import models


class ResNet50Classifier(nn.Module):
    def __init__(self, num_classes: int = 10, pretrained: bool = False, dropout_prob: float = 0.2):
        super().__init__()
        weights = models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        self.model = models.resnet50(weights=weights)
        in_features = self.model.fc.in_features
        self.model.fc = nn.Sequential(
            nn.Dropout(dropout_prob),
            nn.Linear(in_features, num_classes)
        )

    def forward(self, x):
        return self.model(x)
