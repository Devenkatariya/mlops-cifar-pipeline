"""
Visualization — confusion matrix, training curves, per-class bar chart.
"""
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from src.data import CLASSES


def plot_confusion_matrix(cm, save_path: str = "results/confusion_matrix.png"):
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues",
                xticklabels=CLASSES, yticklabels=CLASSES, ax=ax,
                linewidths=0.5, cbar_kws={"label": "Normalized Accuracy"})
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("True", fontsize=12)
    ax.set_title("Confusion Matrix — CIFAR-10 ResNet-18\n(normalized by true class)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"✅ Confusion matrix saved: {save_path}")


def plot_training_curves(metrics_path: str = "results/train_metrics.json",
                         save_path: str = "results/training_curves.png"):
    with open(metrics_path) as f:
        data = json.load(f)
    epochs_data = data["epochs"]
    epochs      = [e["epoch"]     for e in epochs_data]
    train_acc   = [e["train_acc"] for e in epochs_data]
    val_acc     = [e["val_acc"]   for e in epochs_data]
    train_loss  = [e["train_loss"] for e in epochs_data]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].plot(epochs, train_acc, label="Train", color="#4C72B0", linewidth=2)
    axes[0].plot(epochs, val_acc,   label="Val",   color="#C44E52", linewidth=2)
    axes[0].axhline(y=0.85, color="gray", linestyle="--", linewidth=1, label="Quality gate (85%)")
    axes[0].set_title("Accuracy over Epochs", fontweight="bold")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Accuracy")
    axes[0].legend(); axes[0].spines[["top","right"]].set_visible(False)

    axes[1].plot(epochs, train_loss, color="#55A868", linewidth=2)
    axes[1].set_title("Training Loss over Epochs", fontweight="bold")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Loss")
    axes[1].spines[["top","right"]].set_visible(False)

    fig.suptitle("ResNet-18 Training — CIFAR-10", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"✅ Training curves saved: {save_path}")


def plot_per_class_accuracy(metrics_path: str = "results/eval_metrics.json",
                            save_path: str = "results/per_class_accuracy.png"):
    with open(metrics_path) as f:
        metrics = json.load(f)
    accs   = [metrics["per_class_accuracy"][c] for c in CLASSES]
    colors = ["#55A868" if a >= 0.85 else "#C44E52" for a in accs]

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(CLASSES, accs, color=colors, width=0.6, edgecolor="white")
    ax.axhline(y=0.85, color="gray", linestyle="--", linewidth=1.5, label="Quality gate (85%)")
    for bar, acc in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f"{acc:.2f}", ha="center", fontsize=9, fontweight="bold")
    ax.set_title("Per-Class Accuracy — ResNet-18 on CIFAR-10 Test Set", fontweight="bold")
    ax.set_ylabel("Accuracy"); ax.set_ylim(0, 1.05)
    ax.legend(); ax.spines[["top","right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"✅ Per-class accuracy saved: {save_path}")
