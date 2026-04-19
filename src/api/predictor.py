"""
Single-image predictor — loads model from checkpoint and runs inference.
Used by the FastAPI server.
"""
import time
import torch
import torch.nn.functional as F
from PIL import Image
from typing import Dict, Any
from src.model.resnet import build_resnet18
from src.data.augmentation import get_inference_transforms
from src.data.dataset import CLASSES
from src.utils import get_logger, DEVICE

logger = get_logger(__name__)

class CIFARPredictor:
    """Wraps ResNet-18 for single-image prediction with confidence scores."""

    def __init__(self, checkpoint_path: str = "models/best_model.pth"):
        self.device    = DEVICE
        self.transform = get_inference_transforms()
        self.model     = build_resnet18(num_classes=10)
        self._load_checkpoint(checkpoint_path)
        self.model.eval()
        logger.info(f"Predictor ready on {self.device}")

    def _load_checkpoint(self, path: str):
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.to(self.device)
        self.val_acc = ckpt.get("val_acc", "N/A")
        self.epoch   = ckpt.get("epoch", "N/A")
        logger.info(f"Loaded checkpoint (epoch={self.epoch}, val_acc={self.val_acc})")

    @torch.inference_mode()
    def predict(self, image: Image.Image) -> Dict[str, Any]:
        """
        Args:
            image: PIL Image (any size — resized to 32x32 internally)
        Returns:
            dict with predicted_class, confidence, top3_predictions, inference_time_ms
        """
        # Ensure RGB
        if image.mode != "RGB":
            image = image.convert("RGB")

        tensor = self.transform(image).unsqueeze(0).to(self.device)

        t0 = time.perf_counter()
        logits = self.model(tensor)
        probs  = F.softmax(logits, dim=1).squeeze()
        inference_ms = (time.perf_counter() - t0) * 1000

        top3_vals, top3_idxs = probs.topk(3)
        top3 = [
            {"class": CLASSES[idx], "confidence": round(float(val), 4)}
            for val, idx in zip(top3_vals, top3_idxs)
        ]

        pred_idx = probs.argmax().item()
        return {
            "predicted_class":   CLASSES[pred_idx],
            "confidence":        round(float(probs[pred_idx]), 4),
            "top3_predictions":  top3,
            "model_version":     f"epoch_{self.epoch}",
            "inference_time_ms": round(inference_ms, 2),
        }
