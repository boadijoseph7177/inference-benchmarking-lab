"""
Week 2: Batched ResNet inference server.

This server keeps the same client-facing API as Week 1:
each client sends one image to POST /predict and receives one prediction response.

Internally, the server no longer runs inference immediately inside /predict.
Instead, each request is placed into an asyncio queue. A background batch worker
collects multiple waiting requests, stacks their image tensors into one batch,
runs a single ResNet-50 forward pass, and then sends each result back to the
correct waiting client.

This teaches the core idea behind real inference serving systems:
separate request arrival from model execution.

Week 1:
    one request -> one model call

Week 2:
    many independent requests -> queue -> one batched model call -> many responses
"""
import asyncio
import time
import io
import logging
from contextlib import asynccontextmanager
from dataclasses import dataclass, field


import torch
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse

## Logging setup
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

#Batching Configuration
MAX_BATCH_SIZE = 8
MAX_WAIT_MS = 50

model = None
transform = None
device = None
request_queue: asyncio.Queue = None
batch_worker_task = None

@dataclass
class InferenceRequest:
    """A client's request sitting in the queue, waiting to be batched"""
    image_bytes: bytes
    future: asyncio.Future
    arrival_time: float = field(default_factory=time.perf_counter)


async def batch_worker():
    """
    Runs forever in background. Pulls requests off the queue,
    groups them into batches, runs inference once per match, and 
    resolves each request's individual Future with its own result.
    """
    logger.info("Batch worker started")

    while True:
        batch : list[InferenceRequest] = []
        deadline = time.perf_counter() + (MAX_WAIT_MS / 1000)

        #Collect requests until we reach max_batch_size or max_time_ms
        while len(batch) < MAX_BATCH_SIZE:
            timeout = deadline - time.perf_counter()
            if timeout <= 0:
                break
            try:
                req = await asyncio.wait_for(request_queue.get(), timeout=timeout)
                batch.append(req)
            except asyncio.TimeoutError:
                break
        
        if not batch:
            continue

        await process_batch(batch)

async def process_batch(batch: list[InferenceRequest]):
    """Run one model(batch) call for a list of InferenceRequests."""
    t_batch_start = time.perf_counter()

    #Preprocess every image in the batch
    tensors = []
    valid_requests = []

    for req in batch:
        try:
            image = Image.open(io.BytesIO(req.image_bytes)).convert("RGB")
            tensors.append(transform(image))
            valid_requests.append(req)
        except Exception as e:
            req.future.set_exception(e) #bad image: fail this one request
    
    if not tensors: 
        return

    t_preprocess = time.perf_counter()

    # stack individual tensors into one batch
    batch_tensor = torch.stack(tensors).to(device)

    # one forward pass for whole batch
    with torch.no_grad():
        outputs = model(batch_tensor)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
    
    t_inference = time.perf_counter()

    #Resolve each request's futures with its own row of the output
    for i, req in enumerate(valid_requests):
        top5_prob, top5_idx = torch.topk(probabilities[i], 5)
        predictions = [
            {"class_id": int(idx), "probability": float(prob)}
            for idx, prob in zip(top5_idx, top5_prob)
        ]

        queue_wait_ms = (t_batch_start - req.arrival_time) * 1000

        result = {
            "predictions": predictions,
            "timing": {
                "queue_wait_ms": round(queue_wait_ms, 2),
                "preprocess_ms": round((t_preprocess - t_batch_start) * 1000, 2),
                "inference_ms": round((t_inference - t_preprocess) * 1000, 2),
                "total_ms": round((t_inference - req.arrival_time) * 1000, 2),
            },
            "batch_size": len(valid_requests),
            "device": str(device),
        }
        req.future.set_result(result)

    logger.info(f"Processed batch of {len(valid_requests)} in "
                f"{(t_inference - t_batch_start)*1000:.1f}ms")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model when server starts, release when it shuts down"""
    global model, transform, device, request_queue, batch_worker_task

    logger.info("Loading Resnet-50...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ResNet-50 pretrained on ImageNet. weights= is the modern API.
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
    model.to(device)
    model.eval()  # inference mode

    
    transform = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    request_queue = asyncio.Queue()
    batch_worker_task = asyncio.create_task(batch_worker())

    logger.info(f"Server ready. Batching config: max_batch={MAX_BATCH_SIZE}, "
                f"max_wait={MAX_WAIT_MS}ms")

    yield

    batch_worker_task.cancel()
    try:
        await batch_worker_task
    except asyncio.CancelledError:
        pass
    del model


app = FastAPI(
    title="AI Inference Lab - Week 2: Batched Serving",
    lifespan=lifespan,
)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": "resnet50",
        "device": str(device),
        "max_batch_size": MAX_BATCH_SIZE,
        "max_wait_ms": MAX_WAIT_MS,
        "queue_depth": request_queue.qsize() if request_queue else 0,
    }

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """
    Same client-facing contract as Week 1: submit one image, get predictions.
    Internally, this request is queued and processed as part of a batch
    with whoever else happens to be waiting at the same moment.
    """

    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    image_bytes = await file.read()

    #Creates a Future this request will wait on until the batch worker resolves it
    loop = asyncio.get_event_loop()
    future = loop.create_future()

    req = InferenceRequest(image_bytes=image_bytes, future=future)
    await request_queue.put(req)

    result = await future

    return JSONResponse(result)
   