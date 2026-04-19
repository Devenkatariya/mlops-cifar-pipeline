"""Tests for model architecture and training utilities."""
import torch
import pytest
from src.model.resnet import build_resnet18, get_model_info
from src.model.losses import LabelSmoothingCrossEntropy


def test_resnet18_output_shape():
    model = build_resnet18(num_classes=10)
    model.eval()
    x = torch.randn(4, 3, 32, 32)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (4, 10), f"Expected (4,10), got {out.shape}"


def test_resnet18_param_count():
    model = build_resnet18(num_classes=10)
    info  = get_model_info(model)
    # ResNet-18 CIFAR adapted should be ~11M params
    assert 10 < info["total_params_M"] < 15, f"Unexpected param count: {info['total_params_M']}M"


def test_label_smoothing_loss():
    criterion = LabelSmoothingCrossEntropy(smoothing=0.1)
    pred   = torch.randn(8, 10)
    target = torch.randint(0, 10, (8,))
    loss   = criterion(pred, target)
    assert loss.item() > 0
    assert not torch.isnan(loss)


def test_model_trains_one_step():
    import torch.optim as optim
    model = build_resnet18(num_classes=10)
    optimizer = optim.SGD(model.parameters(), lr=0.01)
    criterion = LabelSmoothingCrossEntropy()
    x = torch.randn(4, 3, 32, 32)
    y = torch.randint(0, 10, (4,))
    loss = criterion(model(x), y)
    loss.backward()
    optimizer.step()
    assert loss.item() > 0
