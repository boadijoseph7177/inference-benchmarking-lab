"""
Week 1: Baseline ResNet inference server.

This is the simple model server — it loads ResNet-50,
accepts an image via HTTP POST, runs inference, and returns the result.
"""

import time
import io
import logging
from contextlib import asynccontextmanager

import torch
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse

## Logging setup
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

##Global model state
# We want the model at module level so it loads once
# when the server starts

model = None
transform = None
device = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model when server starts, release when it shuts down"""
    global model, transform, device

    logger.info("Loading Resnet-50...")
    start = time.time()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ResNet-50 pretrained on ImageNet. weights= is the modern API.
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
    model.to(device)
    model.eval()  # inference mode

    # Standard ImageNet preprocessing — every image must go through this
    # before ResNet can interpret it. The mean/std values are the ImageNet
    # dataset statistics.
    transform = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    elapsed_time = time.time() - start
    logger.info(f"Model loaded in {elapsed_time:.2f}s")

    yield  # server runs here

    logger.info("Shutting down - releasing model")
    del model


app = FastAPI(
    title="AI Inference Lab - Week 1",
    description="Baseline Resnet-50 server. No batching, caching. Pure baseline.",
    lifespan=lifespan,
)


@app.get("/health")
def health():
    """Checks that server is alive and that model is loaded"""
    return {"status": "ok", "model": "resnet-50", "device": str(device)}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """
    Accept an image(JPEG, PNG), runs resnet-50 inference, returns top 5 predictions
    This endpoint runs everything synchronous and one image at a time.
    this is intentional - it will serve as the baseline we'll measure everything against.

    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    # Read and preprocess image
    t0 = time.perf_counter()

    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    tensor = (
        transform(image).unsqueeze(0).to(device)
    )  # Add batch dimension: [1, 3, 224, 224]

    t_preprocess = time.perf_counter()

    # Run inference
    with torch.no_grad():
        outputs = model(tensor)
        probabilities = torch.nn.functional.softmax(outputs[0], dim=0)

    t_inference = time.perf_counter()

    # Extract top5 predictions
    top5_prob, top5_idx = torch.topk(probabilities, 5)

    predictions = []

    for idx, prob in zip(top5_idx, top5_prob):
        prediction = {
            "class_id": idx.item(),
            "probability": prob.item()
        }

        predictions.append(prediction)

    # Timing Breakdown
    #The timing code adds tiny overhead, but it is useful for benchmarking.

    timing = {
        "preprocess_ms": round((t_preprocess - t0) * 1000, 2),
        "inference_ms": round((t_inference - t_preprocess) * 1000, 2),
        "total_ms": round((t_inference - t0) * 1000, 2),
    }

    return JSONResponse(
        {
            "predictions": predictions,
            "timing": timing,
            "device": str(device),
        }
    )
