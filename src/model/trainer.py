"""
Training loop with MLflow experiment tracking.
Logs: loss, accuracy, learning rate, epoch time.
Saves best model checkpoint based on validation accuracy.
"""
import os, time, json
import torch
import torch.nn as nn
import torch.optim as optim
import mlflow
import mlflow.pytorch
from tqdm import tqdm
from src.data import get_dataloaders
from src.model.resnet import build_resnet18
from src.model.losses import LabelSmoothingCrossEntropy
from src.utils import get_logger, DEVICE, load_config

logger = get_logger(__name__)

CONFIG_PATH = "configs/train_config.yaml"
MODEL_CONFIG_PATH = "configs/model_config.yaml"
RESULTS_DIR = "results"
MODELS_DIR  = "models"


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss, correct, total = 0, 0, 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * imgs.size(0)
        correct    += (outputs.argmax(1) == labels).sum().item()
        total      += imgs.size(0)
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0, 0, 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        total_loss += loss.item() * imgs.size(0)
        correct    += (outputs.argmax(1) == labels).sum().item()
        total      += imgs.size(0)
    return total_loss / total, correct / total


def train():
    cfg       = load_config(CONFIG_PATH)["training"]
    model_cfg = load_config(MODEL_CONFIG_PATH)["model"]

    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR,  exist_ok=True)
    torch.manual_seed(cfg["seed"])

    # Data
    train_loader, val_loader, _ = get_dataloaders(
        data_dir=load_config(CONFIG_PATH)["data"]["data_dir"],
        batch_size=cfg["batch_size"],
        val_split=load_config(CONFIG_PATH)["data"]["val_split"],
        seed=cfg["seed"],
    )

    # Model, loss, optimizer
    model     = build_resnet18(num_classes=model_cfg["num_classes"]).to(DEVICE)
    criterion = LabelSmoothingCrossEntropy(smoothing=0.1)
    optimizer = optim.SGD(model.parameters(), lr=cfg["learning_rate"],
                          momentum=cfg["momentum"], weight_decay=cfg["weight_decay"],
                          nesterov=True)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["epochs"])

    # MLflow tracking
    mlflow.set_experiment("cifar10-resnet18")
    with mlflow.start_run(run_name=f"resnet18-lr{cfg['learning_rate']}-bs{cfg['batch_size']}"):
        mlflow.log_params({
            "architecture":  model_cfg["architecture"],
            "epochs":        cfg["epochs"],
            "batch_size":    cfg["batch_size"],
            "learning_rate": cfg["learning_rate"],
            "optimizer":     "SGD+Nesterov",
            "scheduler":     "CosineAnnealingLR",
            "loss":          "LabelSmoothingCE",
        })

        best_val_acc = 0.0
        train_metrics = []

        for epoch in range(1, cfg["epochs"] + 1):
            t0 = time.time()
            train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, DEVICE)
            val_loss,   val_acc   = evaluate(model, val_loader, criterion, DEVICE)
            scheduler.step()
            epoch_time = time.time() - t0
            lr = scheduler.get_last_lr()[0]

            # Log to MLflow
            mlflow.log_metrics({
                "train_loss": round(train_loss, 4),
                "train_acc":  round(train_acc,  4),
                "val_loss":   round(val_loss,   4),
                "val_acc":    round(val_acc,    4),
                "lr":         round(lr,          6),
                "epoch_time": round(epoch_time,  2),
            }, step=epoch)

            train_metrics.append({
                "epoch": epoch, "train_acc": round(train_acc, 4),
                "val_acc": round(val_acc, 4), "train_loss": round(train_loss, 4),
            })

            logger.info(f"Epoch {epoch:3d}/{cfg['epochs']} | "
                        f"Train: {train_acc:.4f} | Val: {val_acc:.4f} | "
                        f"LR: {lr:.6f} | {epoch_time:.1f}s")

            # Save best model
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_acc": val_acc,
                    "train_acc": train_acc,
                }, f"{MODELS_DIR}/best_model.pth")
                logger.info(f"  ✅ New best model saved (val_acc={val_acc:.4f})")

        mlflow.log_metric("best_val_acc", best_val_acc)
        mlflow.pytorch.log_model(model, "model")

        # Save metrics JSON for DVC
        with open(f"{RESULTS_DIR}/train_metrics.json", "w") as f:
            json.dump({"best_val_acc": best_val_acc, "epochs": train_metrics}, f, indent=2)

        logger.info(f"Training complete. Best val accuracy: {best_val_acc:.4f}")
        return best_val_acc


if __name__ == "__main__":
    train()
