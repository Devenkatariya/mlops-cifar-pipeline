"""Pydantic schemas for the prediction API."""
from pydantic import BaseModel
from typing import Dict, List

class PredictionResponse(BaseModel):
    predicted_class: str
    confidence: float
    top3_predictions: List[Dict[str, float]]
    model_version: str
    inference_time_ms: float

class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_name: str
    device: str
