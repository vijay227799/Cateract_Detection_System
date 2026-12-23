from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models

# Index order matches torchvision ImageFolder (classes are sorted alphabetically).
# So label 0 = cataract, label 1 = normal.
CLASS_NAMES = ["cataract", "normal"]

# ImageNet normalisation statistics (required by the pretrained ResNet weights)
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def build_model(num_classes=len(CLASS_NAMES), pretrained=False):
    """ResNet18 with its final layer replaced for our classes."""
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def load_model(checkpoint_path, device="cpu"):
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"No trained model found at '{checkpoint_path}'. "
            "Train the model first with:  python -m src.train"
        )
    model = build_model(pretrained=False)
    state_dict = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model
