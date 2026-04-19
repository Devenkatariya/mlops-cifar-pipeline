"""
FastAPI server — upload an image, get a CIFAR-10 class prediction.
Endpoints: POST /predict, GET /health, GET /classes
"""
import io
from contextlib import asynccontextmanager
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

from .predictor import CIFARPredictor
from .schemas import PredictionResponse, HealthResponse
from src.utils import get_logger

logger = get_logger(__name__)

_predictor = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global _predictor
    logger.info("Loading model for serving...")
    _predictor = CIFARPredictor(checkpoint_path="models/best_model.pth")
    logger.info("Server ready.")
    yield
    logger.info("Shutting down.")

app = FastAPI(
    title="CIFAR-10 Image Classifier",
    description="Upload any image — ResNet-18 predicts which of 10 CIFAR-10 classes it belongs to.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_methods=["*"], allow_headers=["*"])


@app.get("/health", response_model=HealthResponse)
async def health():
    from src.utils import DEVICE
    return HealthResponse(
        status="ok",
        model_loaded=_predictor is not None,
        model_name="cifar10-resnet18",
        device=str(DEVICE),
    )


@app.post("/predict", response_model=PredictionResponse)
async def predict(file: UploadFile = File(...)):
    if _predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet.")

    # Validate file type
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image.")

    contents = await file.read()
    image = Image.open(io.BytesIO(contents))
    result = _predictor.predict(image)
    return PredictionResponse(**result)


@app.get("/classes")
async def get_classes():
    from src.data.dataset import CLASSES
    return {"classes": CLASSES, "num_classes": len(CLASSES)}
