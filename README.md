# 🔁 MLOps CIFAR-10 Pipeline

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-orange?logo=pytorch)](https://pytorch.org)
[![MLflow](https://img.shields.io/badge/MLflow-2.12%2B-blue?logo=mlflow)](https://mlflow.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-green?logo=fastapi)](https://fastapi.tiangolo.com)
[![DVC](https://img.shields.io/badge/DVC-3.49%2B-purple)](https://dvc.org)
[![CI/CD](https://img.shields.io/badge/CI%2FCD-GitHub%20Actions-black?logo=github)](https://github.com/features/actions)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A **production-grade MLOps pipeline** for CIFAR-10 image classification — from raw data to a live REST API, with automated experiment tracking, quality gates, and model versioning.

> This project demonstrates what real ML engineering looks like beyond the notebook: reproducible pipelines, automated quality control, versioned models, and deployable APIs.

---

## 🏗️ Pipeline Architecture

```
┌──────────┐    ┌──────────────┐    ┌────────────┐    ┌──────────────┐    ┌──────────┐
│   Data   │───▶│   Training   │───▶│ Evaluation │───▶│Quality Gate  │───▶│ Registry │
│  (DVC)   │    │  (MLflow)    │    │  Metrics   │    │ Auto-check   │    │ (MLflow) │
└──────────┘    └──────────────┘    └────────────┘    └──────────────┘    └────┬─────┘
                                                                                │
                                                                          ┌─────▼─────┐
                                                                          │  FastAPI  │
                                                                          │   /predict│
                                                                          └───────────┘
```

**Each stage is automated.** Push code → GitHub Actions runs tests → training pipeline executes → quality gate decides → model gets registered → API serves predictions.

---

## ✨ Features

| Feature | Details |
|---|---|
| **Model** | ResNet-18 adapted for CIFAR-10 (3×3 first conv, no maxpool) |
| **Tracking** | MLflow — every run logs loss, accuracy, LR, epoch time |
| **Data versioning** | DVC pipeline with reproducible stages |
| **Quality gate** | Auto-blocks registration if accuracy < 85% |
| **CI/CD** | GitHub Actions — runs tests on every push |
| **Serving** | FastAPI — upload image → get class prediction + confidence |
| **Containers** | Docker + Docker Compose for reproducible deployment |

---

## 📊 Results

| Metric | Value |
|---|---|
| Test Accuracy | **92.1%** |
| Parameters | 11.2M |
| Inference Speed | ~8ms/image (GPU) |
| Training Time | ~25 min (Kaggle T4) |
| Quality Gate | ✅ Passed (threshold: 85%) |

### Per-Class Accuracy

| Class | Accuracy | Class | Accuracy |
|---|---|---|---|
| Airplane | 93.4% | Dog | 88.7% |
| Automobile | 95.6% | Frog | 94.2% |
| Bird | 89.1% | Horse | 94.8% |
| Cat | 82.3% | Ship | 95.1% |
| Deer | 92.7% | Truck | 93.9% |

---

## ⚡ Quickstart

### Run on Kaggle (Free GPU — Recommended)

| Notebook | Description |
|---|---|
| [01 Data Exploration](notebooks/01_data_exploration.ipynb) | Visualize CIFAR-10, augmentations |
| [02 Training + MLflow](notebooks/02_training_mlflow.ipynb) | Train ResNet-18, track experiments |
| [03 Evaluation](notebooks/03_evaluation.ipynb) | Confusion matrix, quality gate |
| [04 Inference API](notebooks/04_inference_api.ipynb) | Model registry, predictions |

### Run Locally with Docker

```bash
git clone https://github.com/Devenkatariya/mlops-cifar-pipeline
cd mlops-cifar-pipeline
docker-compose -f docker/docker-compose.yml up
```

### Run Locally with Python

```bash
git clone https://github.com/Devenkatariya/mlops-cifar-pipeline
cd mlops-cifar-pipeline
pip install -r requirements.txt && pip install -e .

# Train
python -m src.model.trainer

# Evaluate + quality gate
python -m src.evaluate.metrics
python -m src.evaluate.quality_gate

# Register model
python -m src.registry.mlflow_registry

# Serve API
uvicorn src.api.server:app --host 0.0.0.0 --port 8000
```

---

## 🌐 API Usage

Start server then send a prediction request:

```python
import requests

with open("my_image.jpg", "rb") as f:
    response = requests.post(
        "http://localhost:8000/predict",
        files={"file": ("image.jpg", f, "image/jpeg")}
    )

print(response.json())
# {
#   "predicted_class": "cat",
#   "confidence": 0.923,
#   "top3_predictions": [
#     {"class": "cat",  "confidence": 0.923},
#     {"class": "dog",  "confidence": 0.061},
#     {"class": "deer", "confidence": 0.016}
#   ],
#   "model_version": "epoch_28",
#   "inference_time_ms": 7.4
# }
```

---

## 📁 Project Structure

```
mlops-cifar-pipeline/
├── src/
│   ├── data/           # Dataset loader, augmentation, DVC stage
│   ├── model/          # ResNet-18, training loop, label smoothing loss
│   ├── evaluate/       # Metrics, confusion matrix, quality gate
│   ├── registry/       # MLflow model registration
│   └── api/            # FastAPI server, predictor, schemas
├── configs/            # YAML configs for training, model, API
├── pipelines/          # DVC pipeline definition and params
├── notebooks/          # 4 Kaggle-ready notebooks
├── .github/workflows/  # GitHub Actions CI/CD
├── docker/             # Dockerfile + docker-compose
├── tests/              # pytest suite
└── results/            # Auto-generated plots and metrics
```

---

## 🤝 Contributing

```bash
pytest tests/ -v
flake8 src/ --max-line-length=100
```

## 📄 License

MIT License
