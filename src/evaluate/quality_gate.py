"""
Quality gate — blocks model registration if it doesn't meet thresholds.
This is the MLOps guardrail that prevents bad models from reaching production.
"""
import json
import sys
from src.utils import get_logger, load_config

logger = get_logger(__name__)


def check_quality_gate(
    metrics_path: str = "results/eval_metrics.json",
    config_path:  str = "configs/train_config.yaml",
) -> bool:
    """
    Returns True if model passes all quality checks, False otherwise.
    If False, the DVC pipeline halts and the model is NOT registered.
    """
    cfg = load_config(config_path)["quality_gate"]
    with open(metrics_path) as f:
        metrics = json.load(f)

    overall_acc = metrics["overall_accuracy"]
    min_acc     = cfg["min_accuracy"]
    min_class   = cfg["min_per_class_accuracy"]

    passed = True

    # Check 1 — overall accuracy
    if overall_acc < min_acc:
        logger.error(f"❌ QUALITY GATE FAILED: overall accuracy {overall_acc:.4f} < {min_acc}")
        passed = False
    else:
        logger.info(f"✅ Overall accuracy: {overall_acc:.4f} >= {min_acc}")

    # Check 2 — per-class accuracy (no single class too bad)
    for cls, acc in metrics["per_class_accuracy"].items():
        if acc < min_class:
            logger.warning(f"⚠️  Class '{cls}' accuracy {acc:.4f} < {min_class}")
            passed = False
        else:
            logger.info(f"✅ Class '{cls}': {acc:.4f}")

    if passed:
        logger.info("✅ ALL QUALITY GATES PASSED — model approved for registration")
    else:
        logger.error("❌ QUALITY GATE FAILED — model will NOT be registered")

    return passed


if __name__ == "__main__":
    passed = check_quality_gate()
    sys.exit(0 if passed else 1)
