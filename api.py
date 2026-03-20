"""
Anomaly Detection REST API
============================
FastAPI server exposing model inference for factory integration.
Supports single-image inspection, batch scoring, and model hot-swapping.
"""

from __future__ import annotations

import base64
import io
import logging
import time
from contextlib import asynccontextmanager
from typing import Annotated

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
from starlette.responses import Response

from ..models.patchcore import PatchCore
from ..models.padim import PaDiM
from ..detection.postprocessor import AnomalyPostprocessor
from ..utils.config import load_config
from ..utils.logger import setup_logging

logger = logging.getLogger(__name__)

# ─── Prometheus metrics ────────────────────────────────────────────────────
REQUESTS_TOTAL  = Counter("anomaly_requests_total",  "Total requests", ["status"])
INFERENCE_MS    = Histogram("anomaly_inference_ms",  "Inference latency",
                             buckets=[5, 10, 20, 40, 80, 160, 320])
ANOMALY_SCORES  = Histogram("anomaly_score_dist",    "Anomaly score distribution",
                             buckets=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])

# ─── App state ─────────────────────────────────────────────────────────────
_state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging()
    cfg = load_config()

    logger.info("Loading anomaly detection model: %s", cfg.model.name)
    if cfg.model.name == "patchcore":
        _state["model"] = PatchCore.load(cfg.model.checkpoint, device=cfg.model.device)
    elif cfg.model.name == "padim":
        _state["model"] = PaDiM.load(cfg.model.checkpoint, device=cfg.model.device)
    else:
        raise ValueError(f"Unknown model: {cfg.model.name}")

    _state["threshold"]     = cfg.threshold.value
    _state["postprocessor"] = AnomalyPostprocessor(
        gaussian_sigma=cfg.postprocessor.gaussian_sigma,
    )
    logger.info("Anomaly Detection API ready | threshold=%.4f", cfg.threshold.value)
    yield
    _state.clear()


app = FastAPI(
    title="Unsupervised Anomaly Detection API",
    description=(
        "Zero-label visual anomaly detection for industrial inspection.\n\n"
        "Detects surface defects in manufacturing images using deep feature "
        "extraction + density estimation. No defect labels required."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# ─── Endpoints ─────────────────────────────────────────────────────────────

@app.get("/health", tags=["System"])
async def health():
    return {"status": "ok", "model_loaded": "model" in _state}


@app.get("/metrics", tags=["System"])
async def prometheus_metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/api/v1/inspect", tags=["Inference"])
async def inspect_image(
    file: Annotated[UploadFile, File(description="Image to inspect (JPEG / PNG)")],
    return_heatmap: Annotated[bool, Query(description="Include base64 heatmap in response")] = True,
    threshold: Annotated[float | None, Query(ge=0.0, le=1.0)] = None,
):
    """
    Inspect a single image for surface anomalies.

    Returns the anomaly score, binary decision (normal/anomaly),
    top anomaly region bounding boxes, and optionally a heatmap overlay.
    """
    t_start = time.perf_counter()
    REQUESTS_TOTAL.labels(status="started").inc()

    frame = await _decode_image(file)
    image_tensor = _to_tensor(frame)

    model = _state["model"]
    score, heatmap = model.predict(image_tensor)

    post = _state["postprocessor"]
    heatmap = post.smooth(heatmap)
    heatmap_norm = post.normalize(heatmap)

    thresh = threshold if threshold is not None else _state["threshold"]
    is_anomalous = bool(score >= thresh)

    top_regions = post.extract_top_regions(heatmap_norm, n=5)

    elapsed_ms = (time.perf_counter() - t_start) * 1000
    INFERENCE_MS.observe(elapsed_ms)
    ANOMALY_SCORES.observe(min(1.0, score))
    REQUESTS_TOTAL.labels(status="success").inc()

    response: dict = {
        "filename":           file.filename,
        "anomaly_score":      round(score, 6),
        "normalised_score":   round(float(heatmap_norm.max()), 4),
        "is_anomalous":       is_anomalous,
        "threshold":          thresh,
        "top_anomaly_regions": top_regions,
        "inference_ms":       round(elapsed_ms, 2),
        "timestamp":          time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    if return_heatmap:
        overlay = post.create_overlay(frame, heatmap_norm)
        _, buf = cv2.imencode(".png", overlay)
        response["heatmap_b64"] = base64.b64encode(buf).decode("utf-8")

    return JSONResponse(content=response)


@app.get("/api/v1/model/info", tags=["Model"])
async def model_info():
    """Return metadata about the loaded model."""
    model = _state.get("model")
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded.")

    return {
        "model_type":  type(model).__name__,
        "backbone":    getattr(model, "backbone", "unknown"),
        "layers":      getattr(model, "layers", []),
        "is_fitted":   getattr(model, "_is_fitted", False),
        "threshold":   _state["threshold"],
    }


# ─── Helpers ───────────────────────────────────────────────────────────────

async def _decode_image(file: UploadFile) -> np.ndarray:
    if file.content_type not in ("image/jpeg", "image/png", "image/bmp", "image/tiff"):
        raise HTTPException(status_code=415, detail=f"Unsupported: {file.content_type}")
    raw = await file.read()
    arr = np.frombuffer(raw, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=400, detail="Failed to decode image.")
    return frame


def _to_tensor(frame: np.ndarray):
    """Convert BGR OpenCV image to normalised PyTorch tensor."""
    import torch
    from torchvision import transforms

    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return transform(rgb).unsqueeze(0)
