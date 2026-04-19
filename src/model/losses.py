"""Loss functions and label smoothing."""
import torch
import torch.nn as nn


class LabelSmoothingCrossEntropy(nn.Module):
    """
    Cross-entropy with label smoothing — improves generalization.
    Smoothing=0.1 means 10% of probability mass is distributed
    uniformly across all classes instead of all going to the true class.
    """
    def __init__(self, smoothing: float = 0.1):
        super().__init__()
        self.smoothing = smoothing

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        n_classes = pred.size(-1)
        log_prob = nn.functional.log_softmax(pred, dim=-1)
        # Smooth target distribution
        with torch.no_grad():
            smooth_target = torch.full_like(log_prob, self.smoothing / (n_classes - 1))
            smooth_target.scatter_(1, target.unsqueeze(1), 1.0 - self.smoothing)
        loss = -(smooth_target * log_prob).sum(dim=-1)
        return loss.mean()
