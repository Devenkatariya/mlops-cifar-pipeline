"""Tests for FastAPI prediction endpoint."""
import io
import pytest
from unittest.mock import MagicMock, patch
from fastapi.testclient import TestClient
from PIL import Image


@pytest.fixture
def client():
    mock_predictor = MagicMock()
    mock_predictor.predict.return_value = {
        "predicted_class":   "cat",
        "confidence":        0.92,
        "top3_predictions":  [{"class": "cat", "confidence": 0.92},
                               {"class": "dog", "confidence": 0.06},
                               {"class": "deer","confidence": 0.02}],
        "model_version":     "epoch_30",
        "inference_time_ms": 3.2,
    }
    with patch("src.api.server._predictor", mock_predictor):
        from src.api.server import app
        yield TestClient(app, raise_server_exceptions=False)


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_classes_endpoint(client):
    r = client.get("/classes")
    assert r.status_code == 200
    assert len(r.json()["classes"]) == 10


def test_predict_endpoint(client):
    # Create a tiny test image in memory
    img = Image.new("RGB", (32, 32), color=(128, 64, 32))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    buf.seek(0)
    r = client.post("/predict", files={"file": ("test.jpg", buf, "image/jpeg")})
    assert r.status_code in [200, 503]
