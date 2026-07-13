"""DriftGuard FastAPI service.

Endpoints: GET /health, POST /predict, POST /predict/batch, GET /drift (Phase 4).
The model is loaded once at startup (baked models/model.json). Every request is
timed and logged; prediction latency is also returned in the response body.
"""

from __future__ import annotations

import json
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse

from src import data
from src.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    HealthResponse,
    PredictionRequest,
    PredictionResponse,
)
from src.train import MODEL_PATH, REGISTERED_MODEL, load_model

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger("driftguard")

# /drift only *serves* the latest summary produced offline by scripts/simulate_drift.py
# or src/retrain.py — it does NOT recompute, so the heavy Evidently import stays out
# of the serving hot path.
ROOT = Path(__file__).resolve().parents[1]
DRIFT_SUMMARY = ROOT / "reports" / "drift_summary.json"
DRIFT_REPORT = ROOT / "reports" / "drift_report.html"


def _to_frame(items: list[PredictionRequest]) -> pd.DataFrame:
    """Rows in exact FEATURES order (schema field names == feature names)."""
    return pd.DataFrame([i.model_dump() for i in items])[data.FEATURES]


def _predict(model, items: list[PredictionRequest]) -> list[float]:
    preds = model.predict(_to_frame(items))
    # Demand is non-negative; clamp any small negative model output at 0.
    return [max(0.0, float(p)) for p in preds]


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = load_model(MODEL_PATH)
    logger.info("model loaded from %s (%d features)", MODEL_PATH, len(data.FEATURES))
    yield


app = FastAPI(title="DriftGuard", version="1.0", lifespan=lifespan)


@app.middleware("http")
async def log_latency(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - start) * 1000
    logger.info(
        "request method=%s path=%s status=%d latency_ms=%.2f",
        request.method, request.url.path, response.status_code, elapsed_ms,
    )
    response.headers["X-Process-Time-ms"] = f"{elapsed_ms:.2f}"
    return response


@app.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    loaded = getattr(request.app.state, "model", None) is not None
    return HealthResponse(
        status="ok" if loaded else "degraded",
        model_loaded=loaded,
        model_name=REGISTERED_MODEL,
        n_features=len(data.FEATURES),
    )


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: PredictionRequest, request: Request) -> PredictionResponse:
    start = time.perf_counter()
    pred = _predict(request.app.state.model, [payload])[0]
    return PredictionResponse(
        predicted_cnt=round(pred, 2),
        model_name=REGISTERED_MODEL,
        latency_ms=round((time.perf_counter() - start) * 1000, 3),
    )


@app.post("/predict/batch", response_model=BatchPredictionResponse)
def predict_batch(payload: BatchPredictionRequest, request: Request) -> BatchPredictionResponse:
    start = time.perf_counter()
    preds = _predict(request.app.state.model, payload.items)
    return BatchPredictionResponse(
        predictions=[round(p, 2) for p in preds],
        count=len(preds),
        latency_ms=round((time.perf_counter() - start) * 1000, 3),
    )


@app.get("/drift")
def drift_summary():
    """Latest drift summary (JSON) with a link to the HTML report."""
    if DRIFT_SUMMARY.exists():
        summary = json.loads(DRIFT_SUMMARY.read_text())
        summary["report_url"] = "/drift-report"
        return summary
    return {
        "status": "no_report",
        "message": "No drift computed yet. Run scripts/simulate_drift.py.",
        "report_url": "/drift-report",
    }


@app.get("/drift-report", response_class=FileResponse)
def drift_report():
    """The generated Evidently HTML report as a static page."""
    if DRIFT_REPORT.exists():
        return FileResponse(DRIFT_REPORT, media_type="text/html")
    return JSONResponse(
        {"status": "no_report", "message": "Run scripts/simulate_drift.py first."},
        status_code=404,
    )
