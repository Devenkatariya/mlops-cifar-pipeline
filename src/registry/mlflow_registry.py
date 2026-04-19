"""
MLflow model registry — registers the best model as a versioned artifact.
Promotes to 'Production' stage if quality gate passes.
"""
import json, os
import torch
import mlflow
import mlflow.pytorch
from src.model.resnet import build_resnet18
from src.evaluate.quality_gate import check_quality_gate
from src.utils import get_logger, DEVICE

logger = get_logger(__name__)

MODEL_NAME = "cifar10-resnet18"


def register_model(
    checkpoint_path: str = "models/best_model.pth",
    metrics_path:    str = "results/eval_metrics.json",
    tracking_uri:    str = "mlruns",
) -> None:
    mlflow.set_tracking_uri(tracking_uri)

    # Quality gate check before registration
    logger.info("Running quality gate check...")
    passed = check_quality_gate(metrics_path)
    if not passed:
        logger.error("Model failed quality gate — NOT registering.")
        return

    # Load metrics
    with open(metrics_path) as f:
        metrics = json.load(f)

    # Load model
    model = build_resnet18(num_classes=10)
    ckpt  = torch.load(checkpoint_path, map_location=DEVICE)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    # Log and register with MLflow
    mlflow.set_experiment("cifar10-resnet18")
    with mlflow.start_run(run_name="model-registration"):
        mlflow.log_metrics({
            "registered_accuracy": metrics["overall_accuracy"],
        })
        mlflow.log_params({"checkpoint": checkpoint_path})

        # Register model in MLflow Model Registry
        model_info = mlflow.pytorch.log_model(
            model,
            artifact_path="model",
            registered_model_name=MODEL_NAME,
        )

        logger.info(f"✅ Model registered: {MODEL_NAME}")
        logger.info(f"   Accuracy: {metrics['overall_accuracy']:.4f}")
        logger.info(f"   URI: {model_info.model_uri}")

    logger.info("Registration complete.")


if __name__ == "__main__":
    register_model()
