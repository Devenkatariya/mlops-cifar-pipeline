"""
ResNet-18 for CIFAR-10.
Modified from standard ResNet — uses smaller initial conv (3x3 instead of 7x7)
and removes maxpool since CIFAR-10 images are only 32x32.
"""
import torch
import torch.nn as nn
import torchvision.models as tv_models
from typing import Dict, Any
from src.utils import get_logger

logger = get_logger(__name__)


def build_resnet18(num_classes: int = 10, pretrained: bool = False) -> nn.Module:
    """
    ResNet-18 adapted for CIFAR-10 (32x32 images).

    Key modification: replace the first conv layer (7x7, stride=2) with a
    (3x3, stride=1) conv and remove maxpool — standard ResNet would downsample
    32x32 images too aggressively before the residual blocks begin.
    """
    model = tv_models.resnet18(weights=None)

    # CIFAR-10 adaptation — smaller first conv, no maxpool
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()

    # Replace final FC layer for 10 classes
    model.fc = nn.Sequential(
        nn.Dropout(p=0.1),
        nn.Linear(model.fc.in_features, num_classes)
    )

    total_params = sum(p.numel() for p in model.parameters()) / 1e6
    trainable    = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    logger.info(f"ResNet-18 built | Total params: {total_params:.2f}M | Trainable: {trainable:.2f}M")

    return model


def get_model_info(model: nn.Module) -> Dict[str, Any]:
    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total_params":     total,
        "trainable_params": trainable,
        "total_params_M":   round(total / 1e6, 3),
    }
