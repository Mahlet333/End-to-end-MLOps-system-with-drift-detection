"""
deployment/api/app.py

FastAPI inference API.

Endpoints:
  POST /predict        — single image inference
  POST /predict/batch  — batch inference (up to max_batch_size)
  GET  /health         — health check + model info
  GET  /metrics        — Prometheus metrics
  GET  /model/info     — current model version info

Design decisions:
  - Async request handling (FastAPI + uvicorn): handles concurrent requests
    without blocking while GPU is computing
  - Prediction logging: every inference is written to JSONL for drift monitoring
  - Prometheus metrics: exposes latency, throughput, confidence histograms
  - Model hot-swap: model can be reloaded from registry without API restart
  - Input validation: Pydantic schemas validate request before touching model
"""

import time
import json
import base64
import logging
import asyncio
from pathlib import Path
from typing import List, Optional, Dict, Any
from contextlib import asynccontextmanager
from io import BytesIO

import numpy as np
import joblib
from PIL import Image
import torch

from fastapi import FastAPI, HTTPException, BackgroundTasks, UploadFile, File
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, validator

try:
    from prometheus_client import (
        Counter, Histogram, Gauge, generate_latest, CONTENT_TYPE_LATEST
    )
    from fastapi.responses import Response as PrometheusResponse
    PROMETHEUS_AVAILABLE = True
except ImportError:
    PROMETHEUS_AVAILABLE = False

import yaml

logger = logging.getLogger(__name__)

# ─── Prometheus Metrics ───────────────────────────────────────────────────────

if PROMETHEUS_AVAILABLE:
    REQUEST_COUNT   = Counter('inference_requests_total', 'Total inference requests', ['status'])
    REQUEST_LATENCY = Histogram(
        'inference_latency_ms', 'Inference latency in milliseconds',
        buckets=[5, 10, 25, 50, 100, 250, 500, 1000, 2500]
    )
    CONFIDENCE_HIST = Histogram(
        'prediction_confidence', 'Model prediction confidence',
        buckets=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    )
    BATCH_SIZE_HIST = Histogram('batch_size', 'Request batch size', buckets=[1, 2, 4, 8, 16, 32])
    MODEL_VERSION   = Gauge('model_version_info', 'Current model version', ['version', 'stage'])
    ERRORS_TOTAL    = Counter('inference_errors_total', 'Total inference errors', ['error_type'])


# ─── Pydantic Schemas ─────────────────────────────────────────────────────────

class PredictRequest(BaseModel):
    """Single image prediction request."""
    image_base64: str = Field(..., description="Base64-encoded image (PNG or JPEG)")
    image_path: Optional[str] = Field(None, description="Original path (for logging)")
    request_id: Optional[str] = Field(None, description="Client-provided request ID")

    @validator('image_base64')
    def validate_base64(cls, v):
        try:
            base64.b64decode(v)
        except Exception:
            raise ValueError("image_base64 must be valid base64")
        return v


class PredictBatchRequest(BaseModel):
    """Batch prediction request."""
    images: List[PredictRequest]
    request_id: Optional[str] = None


class PredictionResult(BaseModel):
    """Single prediction result."""
    prediction: float = Field(..., description="Defect probability [0, 1]")
    label: int        = Field(..., description="Predicted class (0=good, 1=defect)")
    confidence: float = Field(..., description="Confidence in the predicted class")
    threshold: float  = Field(..., description="Decision threshold used")
    inference_ms: float
    model_version: str
    request_id: Optional[str]


class BatchPredictionResult(BaseModel):
    results: List[PredictionResult]
    total_ms: float
    throughput_rps: float


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: str
    model_stage: str
    uptime_s: float


# ─── Model Server ─────────────────────────────────────────────────────────────

class ModelServer:
    """
    Singleton model server — owns model loading and inference.
    Shared across all API requests.

    Thread-safety: Python's GIL + asyncio's single-thread event loop
    means we don't need explicit locks for inference. A dedicated
    executor is used for CPU-bound inference to avoid blocking the loop.
    """

    def __init__(self):
        self.model = None
        self.feature_extractor = None
        self.feature_selector  = None
        self.threshold         = 0.5
        self.model_version     = "none"
        self.model_stage       = "none"
        self.config            = {}
        self._start_time       = time.time()
        self._prediction_log   = None

    def load_from_registry(self, config: dict):
        """Load the production model from the registry."""
        from models.registry.registry import ModelRegistry
        from pipeline.preprocessing.features import EmbeddingExtractor, AntiLeakageFeatureSelector

        registry = ModelRegistry(
            config['registry']['db_url'],
            config['registry']['artifact_dir'],
        )
        model_id   = config['project']['name']
        stage      = config['deployment']['serving']['model_stage']
        model_meta = registry.get_production_model(model_id)

        if model_meta is None:
            logger.warning(f"No production model found for {model_id}. Using mock.")
            self._load_mock()
            return

        artifact_dir = Path(model_meta.artifact_dir)
        best_fold    = model_meta.best_fold

        # Load ensemble model (best fold)
        model_path = artifact_dir / f'fold_{best_fold}' / 'model.pkl'
        self.model = joblib.load(model_path)
        logger.info(f"Loaded model from {model_path}")

        # Load feature selector (best fold)
        selector_path = artifact_dir / f'fold_{best_fold}' / f'selector_fold{best_fold}.pkl'
        self.feature_selector = AntiLeakageFeatureSelector.load(str(selector_path))
        logger.info(f"Loaded feature selector from {selector_path}")

        # Load training result for threshold
        result_path = artifact_dir / 'training_result.json'
        if result_path.exists():
            with open(result_path) as f:
                result_data = json.load(f)
            fold_data = result_data['fold_results'][best_fold]
            self.threshold = fold_data.get('best_threshold', 0.5)

        self.feature_extractor = EmbeddingExtractor(
            backbone_name=config['features']['backbone']
        )
        self.model_version = model_meta.version
        self.model_stage   = model_meta.stage
        self.config        = config

        if PROMETHEUS_AVAILABLE:
            MODEL_VERSION.labels(version=self.model_version, stage=self.model_stage).set(1)

        logger.info(
            f"Model loaded: version={self.model_version}, "
            f"stage={self.model_stage}, threshold={self.threshold:.3f}"
        )

    def _load_mock(self):
        """Load a mock model for development/testing."""
        from sklearn.ensemble import RandomForestClassifier
        import numpy as np
        rng = np.random.default_rng(42)
        X_mock = rng.random((100, 128))
        y_mock = rng.integers(0, 2, 100)
        self.model = RandomForestClassifier(n_estimators=10, random_state=42)
        self.model.fit(X_mock, y_mock)
        self.threshold    = 0.5
        self.model_version = "mock-v0"
        self.model_stage   = "development"
        logger.warning("Loaded MOCK model — for development only")

    def _preprocess_image(self, image_bytes: bytes) -> np.ndarray:
        """Decode image bytes → embedding vector."""
        img = Image.open(BytesIO(image_bytes)).convert('RGB')

        if self.feature_extractor is not None:
            # Use proper embedding extractor
            import tempfile, os
            with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as f:
                img.save(f.name)
                embedding = self.feature_extractor.extract_batch([f.name])
            os.unlink(f.name)
        else:
            # Mock: return random 128-dim vector
            embedding = np.random.randn(1, 128).astype(np.float32)

        # Apply feature selection
        if self.feature_selector is not None:
            embedding = self.feature_selector.transform(embedding)

        return embedding

    def predict_single(self, image_bytes: bytes) -> Dict[str, Any]:
        """Run inference on a single image."""
        t0 = time.perf_counter()

        features = self._preprocess_image(image_bytes)
        proba = self.model.predict_proba(features)[0, 1]
        label = int(proba >= self.threshold)
        confidence = float(proba if label == 1 else 1 - proba)

        inference_ms = (time.perf_counter() - t0) * 1000

        return {
            'prediction': float(proba),
            'label':      label,
            'confidence': confidence,
            'threshold':  self.threshold,
            'inference_ms': inference_ms,
            'embedding':  features.flatten().tolist(),
        }

    def predict_batch(self, images_bytes: List[bytes]) -> List[Dict[str, Any]]:
        """Run inference on a batch of images."""
        results = []
        for img_bytes in images_bytes:
            results.append(self.predict_single(img_bytes))
        return results

    def setup_prediction_log(self, log_path: str):
        """Initialize prediction log file."""
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        self._prediction_log = open(log_path, 'a', buffering=1)  # line-buffered
        logger.info(f"Prediction log: {log_path}")

    def log_prediction(self, result: dict, image_path: Optional[str] = None):
        """Write prediction to JSONL log for drift monitoring."""
        if self._prediction_log is None:
            return
        record = {
            'timestamp':     time.time(),
            'image_path':    image_path,
            'prediction':    result['prediction'],
            'label':         result['label'],
            'confidence':    result['confidence'],
            'inference_ms':  result['inference_ms'],
            'embedding':     result.get('embedding', []),
            'model_version': self.model_version,
        }
        self._prediction_log.write(json.dumps(record) + '\n')


# ─── App Factory ──────────────────────────────────────────────────────────────

# Global server instance (singleton)
server = ModelServer()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model on startup, cleanup on shutdown."""
    config_path = 'configs/pipeline_config.yaml'
    if Path(config_path).exists():
        with open(config_path) as f:
            config = yaml.safe_load(f)
        server.load_from_registry(config)
        log_path = config.get('monitoring', {}).get('prediction_log_path',
                              'monitoring/logs/predictions.jsonl')
        server.setup_prediction_log(log_path)
    else:
        server._load_mock()
        server.setup_prediction_log('monitoring/logs/predictions.jsonl')

    logger.info("API ready")
    yield
    # Cleanup
    if server._prediction_log:
        server._prediction_log.close()
    logger.info("API shutdown complete")


app = FastAPI(
    title="Surface Inspection MLOps API",
    description="End-to-end ML inference with drift monitoring",
    version="1.0.0",
    lifespan=lifespan,
)


# ─── Endpoints ────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse)
async def health():
    """Health check — returns model status and uptime."""
    return HealthResponse(
        status="healthy" if server.model is not None else "degraded",
        model_loaded=server.model is not None,
        model_version=server.model_version,
        model_stage=server.model_stage,
        uptime_s=time.time() - server._start_time,
    )


@app.post("/predict", response_model=PredictionResult)
async def predict(
    file: UploadFile = File(...),
    background_tasks: BackgroundTasks = None,
):
    """
    Single image inference.
    Accepts multipart file upload (PNG/JPEG).
    """
    if server.model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        image_bytes = await file.read()
        t0 = time.perf_counter()

        # Run inference in thread pool (CPU-bound, don't block event loop)
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(
            None, server.predict_single, image_bytes
        )

        total_ms = (time.perf_counter() - t0) * 1000

        # Prometheus metrics
        if PROMETHEUS_AVAILABLE:
            REQUEST_COUNT.labels(status='success').inc()
            REQUEST_LATENCY.observe(total_ms)
            CONFIDENCE_HIST.observe(result['confidence'])

        # Log prediction asynchronously
        if background_tasks:
            background_tasks.add_task(
                server.log_prediction, result, file.filename
            )

        return PredictionResult(
            prediction=result['prediction'],
            label=result['label'],
            confidence=result['confidence'],
            threshold=result['threshold'],
            inference_ms=result['inference_ms'],
            model_version=server.model_version,
            request_id=None,
        )

    except Exception as e:
        if PROMETHEUS_AVAILABLE:
            REQUEST_COUNT.labels(status='error').inc()
            ERRORS_TOTAL.labels(error_type=type(e).__name__).inc()
        logger.error(f"Inference error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/batch", response_model=BatchPredictionResult)
async def predict_batch(files: List[UploadFile] = File(...)):
    """Batch inference. Processes up to max_batch_size images."""
    if server.model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    max_batch = 32  # from config
    if len(files) > max_batch:
        raise HTTPException(
            status_code=400,
            detail=f"Batch size {len(files)} exceeds maximum {max_batch}"
        )

    t0 = time.perf_counter()
    images_bytes = [await f.read() for f in files]

    loop = asyncio.get_event_loop()
    results_raw = await loop.run_in_executor(
        None, server.predict_batch, images_bytes
    )

    total_ms = (time.perf_counter() - t0) * 1000

    if PROMETHEUS_AVAILABLE:
        BATCH_SIZE_HIST.observe(len(files))
        REQUEST_COUNT.labels(status='success').inc(len(files))
        REQUEST_LATENCY.observe(total_ms / len(files))

    results = [
        PredictionResult(
            prediction=r['prediction'],
            label=r['label'],
            confidence=r['confidence'],
            threshold=r['threshold'],
            inference_ms=r['inference_ms'],
            model_version=server.model_version,
            request_id=None,
        )
        for r in results_raw
    ]

    return BatchPredictionResult(
        results=results,
        total_ms=total_ms,
        throughput_rps=len(files) / (total_ms / 1000),
    )


@app.get("/model/info")
async def model_info():
    """Return current model metadata."""
    return {
        'model_version': server.model_version,
        'model_stage':   server.model_stage,
        'threshold':     server.threshold,
        'model_loaded':  server.model is not None,
    }


@app.post("/model/reload")
async def reload_model():
    """
    Hot-swap the model without restarting the API.
    Call this after a new model version is promoted to production.
    """
    config_path = 'configs/pipeline_config.yaml'
    if not Path(config_path).exists():
        raise HTTPException(status_code=500, detail="Config not found")

    with open(config_path) as f:
        config = yaml.safe_load(f)

    old_version = server.model_version
    server.load_from_registry(config)
    return {
        'status': 'reloaded',
        'old_version': old_version,
        'new_version': server.model_version,
    }


if PROMETHEUS_AVAILABLE:
    @app.get("/metrics")
    async def metrics():
        """Prometheus metrics endpoint."""
        return PrometheusResponse(
            generate_latest(),
            media_type=CONTENT_TYPE_LATEST,
        )


# ─── Main ─────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    import uvicorn
    uvicorn.run(
        "deployment.api.app:app",
        host="0.0.0.0",
        port=8000,
        workers=1,     # 1 worker when using GPU (don't share GPU across processes)
        reload=False,
    )
