"""Anomaly detection API: serves the trained model and exposes Prometheus metrics."""
import hashlib
import io
import json
import logging
import os
import time
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock
from typing import Optional

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, ConfigDict, Field

PREDICTIONS = Counter("anomaly_predictions_total", "Predictions made", ["server", "result"])
LATENCY = Histogram("anomaly_prediction_seconds", "Time spent computing one prediction")
LAST_SCORE = Gauge("anomaly_score", "Last anomaly score per server", ["server"])
LAST_FLAG = Gauge("anomaly_flag", "1 if the last prediction was an anomaly, else 0", ["server"])
MODEL_LOADED = Gauge("anomaly_model_loaded", "1 if a model is loaded")
ANOMALY_RATE = Gauge(
    "anomaly_rate_5m", "Fraction of recent predictions flagged as anomalous", ["server"]
)
LAST_PREDICTION = Gauge(
    "anomaly_last_prediction_timestamp_seconds", "Unix time of the latest prediction", ["server"]
)

state = {"model": None, "meta": {}}
reload_lock = Lock()
prediction_lock = Lock()
prediction_history = {"web01": deque(), "db01": deque()}


def _load_model() -> bool:
    """Load model.joblib + metadata.json from MODEL_DIR. Returns True if loaded."""
    model_dir = Path(os.environ.get("MODEL_DIR", "models/current")).resolve()
    model_file, meta_file = model_dir / "model.joblib", model_dir / "metadata.json"
    global state
    try:
        meta = json.loads(meta_file.read_text())
        data = model_file.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if meta.get("model_sha256", digest) != digest:
            raise ValueError("Incorrect model digest")
        meta["model_sha256"] = digest
        model = joblib.load(io.BytesIO(data))
        expected = ["cpu_pct", "mem_pct", "disk_pct", "load1", "net_rx_kbps", "net_tx_kbps", "is_web01", "is_db01"]
        if meta["features"] != expected or not callable(getattr(model, "score_samples", None)):
            raise ValueError("Unsupported model")
        if list(model.feature_names_in_) != meta["features"] or meta["servers"] != ["web01", "db01"]:
            raise ValueError("Incompatible feature schema")
    except FileNotFoundError:
        MODEL_LOADED.set(int(state["model"] is not None))
        return False
    except Exception:
        # Third-party model deserializers can raise model-specific errors.
        logging.getLogger(__name__).exception("Cannot load model from %s", model_dir)
        return False
    state = {"model": model, "meta": meta}
    MODEL_LOADED.set(1)
    return True


def load_model() -> bool:
    with reload_lock:
        return _load_model()


def record_prediction(server, anomaly):
    now = time.time()
    with prediction_lock:
        history = prediction_history[server]
        while history and history[0][0] <= now - 300:
            history.popleft()
        history.append((now, anomaly))
        ANOMALY_RATE.labels(server).set(sum(flag for _, flag in history) / len(history))
        LAST_PREDICTION.labels(server).set(now)


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_model()
    yield


app = FastAPI(title="Infra Anomaly API", version="0.1.0", lifespan=lifespan)


class ServerMetrics(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    server: str = Field(examples=["web01"])
    cpu_pct: float = Field(ge=0, le=100)
    mem_pct: float = Field(ge=0, le=100)
    disk_pct: float = Field(ge=0, le=100)
    load1: float = Field(ge=0)
    net_rx_kbps: float = Field(ge=0)
    net_tx_kbps: float = Field(ge=0)


class Prediction(BaseModel):
    server: str
    anomaly: bool
    score: float
    model_version: Optional[str] = None


@app.get("/health")
def health():
    meta = state["meta"]
    return {
        "status": "ok",
        "model_loaded": state["model"] is not None,
        "model_version": meta.get("model_version"),
        "run_id": meta.get("mlflow_run_id"),
        "model_sha256": meta.get("model_sha256"),
        "trained_at": meta.get("trained_at"),
    }


@app.post("/predict", response_model=Prediction)
def predict(m: ServerMetrics):
    snapshot = state
    model, meta = snapshot["model"], snapshot["meta"]
    if model is None:
        raise HTTPException(503, "No model loaded. Run `python src/train.py`, then POST /reload.")
    if m.server not in meta["servers"]:
        raise HTTPException(422, f"Unknown server '{m.server}'. Known servers: {meta['servers']}")

    start = time.perf_counter()
    row = m.model_dump()
    for s in meta["servers"]:
        row[f"is_{s}"] = int(m.server == s)
    X = pd.DataFrame([row])[meta["features"]]

    anomaly = bool(model.predict(X)[0] == -1)
    score = float(-model.score_samples(X)[0])  # higher = more abnormal

    LATENCY.observe(time.perf_counter() - start)
    PREDICTIONS.labels(m.server, "anomaly" if anomaly else "normal").inc()
    record_prediction(m.server, anomaly)
    LAST_SCORE.labels(m.server).set(score)
    LAST_FLAG.labels(m.server).set(1 if anomaly else 0)
    return Prediction(server=m.server, anomaly=anomaly, score=round(score, 4),
                      model_version=meta.get("model_version"))


@app.post("/reload")
def reload_model():
    """Load the newest model from disk (after retraining) without restarting."""
    if not load_model():
        raise HTTPException(404, "No usable model found in MODEL_DIR.")
    return {"reloaded": True, "model_version": state["meta"].get("model_version")}


@app.get("/metrics", include_in_schema=False)
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
