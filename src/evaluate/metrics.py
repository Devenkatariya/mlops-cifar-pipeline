"""
Evaluation — per-class accuracy, confusion matrix, full metrics report.
"""
import os, json
import torch
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from src.data import get_dataloaders, CLASSES
from src.model.resnet import build_resnet18
from src.utils import get_logger, DEVICE, load_config

logger = get_logger(__name__)


def load_model_from_checkpoint(checkpoint_path: str, num_classes: int = 10):
    model = build_resnet18(num_classes=num_classes)
    ckpt  = torch.load(checkpoint_path, map_location=DEVICE)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(DEVICE).eval()
    logger.info(f"Model loaded from {checkpoint_path} (val_acc={ckpt.get('val_acc', 'N/A')})")
    return model


@torch.no_grad()
def run_evaluation(model, test_loader):
    all_preds, all_labels = [], []
    for imgs, labels in test_loader:
        imgs = imgs.to(DEVICE)
        preds = model(imgs).argmax(1).cpu()
        all_preds.extend(preds.numpy())
        all_labels.extend(labels.numpy())
    return np.array(all_labels), np.array(all_preds)


def compute_metrics(labels, preds):
    overall_acc = (labels == preds).mean()
    cm = confusion_matrix(labels, preds)
    per_class_acc = cm.diagonal() / cm.sum(axis=1)
    report = classification_report(labels, preds, target_names=CLASSES, output_dict=True)
    return {
        "overall_accuracy":   round(float(overall_acc), 4),
        "per_class_accuracy": {cls: round(float(acc), 4)
                               for cls, acc in zip(CLASSES, per_class_acc)},
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
    }


def evaluate_and_save(
    checkpoint_path: str = "models/best_model.pth",
    results_dir: str = "results",
):
    os.makedirs(results_dir, exist_ok=True)
    cfg = load_config("configs/train_config.yaml")

    _, _, test_loader = get_dataloaders(
        data_dir=cfg["data"]["data_dir"],
        batch_size=cfg["training"]["batch_size"],
    )

    model  = load_model_from_checkpoint(checkpoint_path)
    labels, preds = run_evaluation(model, test_loader)
    metrics = compute_metrics(labels, preds)

    logger.info(f"Overall accuracy : {metrics['overall_accuracy']:.4f}")
    logger.info("Per-class accuracy:")
    for cls, acc in metrics["per_class_accuracy"].items():
        logger.info(f"  {cls:<12}: {acc:.4f}")

    # Save for DVC
    save_metrics = {
        "overall_accuracy": metrics["overall_accuracy"],
        "per_class_accuracy": metrics["per_class_accuracy"],
    }
    with open(f"{results_dir}/eval_metrics.json", "w") as f:
        json.dump(save_metrics, f, indent=2)

    return metrics


if __name__ == "__main__":
    evaluate_and_save()
