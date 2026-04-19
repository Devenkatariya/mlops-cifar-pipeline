"""Tests for evaluation metrics and quality gate."""
import numpy as np
import pytest
from src.evaluate.metrics import compute_metrics
from src.data.dataset import CLASSES


def test_compute_metrics_perfect():
    labels = np.arange(10)
    preds  = np.arange(10)
    metrics = compute_metrics(labels, preds)
    assert metrics["overall_accuracy"] == 1.0


def test_compute_metrics_all_wrong():
    labels = np.zeros(10, dtype=int)
    preds  = np.ones(10,  dtype=int)
    metrics = compute_metrics(labels, preds)
    assert metrics["overall_accuracy"] == 0.0


def test_quality_gate_pass(tmp_path):
    import json
    from src.evaluate.quality_gate import check_quality_gate
    metrics = {
        "overall_accuracy": 0.90,
        "per_class_accuracy": {c: 0.88 for c in CLASSES}
    }
    metrics_file = tmp_path / "eval_metrics.json"
    metrics_file.write_text(json.dumps(metrics))
    result = check_quality_gate(str(metrics_file), "configs/train_config.yaml")
    assert result is True


def test_quality_gate_fail(tmp_path):
    import json
    from src.evaluate.quality_gate import check_quality_gate
    metrics = {
        "overall_accuracy": 0.70,
        "per_class_accuracy": {c: 0.65 for c in CLASSES}
    }
    metrics_file = tmp_path / "eval_metrics.json"
    metrics_file.write_text(json.dumps(metrics))
    result = check_quality_gate(str(metrics_file), "configs/train_config.yaml")
    assert result is False
