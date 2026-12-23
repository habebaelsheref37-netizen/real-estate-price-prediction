from __future__ import annotations

import hashlib
import json
import logging
import math
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request

from . import monitoring
from .schemas import HealthResponse, PredictionRequest, PredictionResponse

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MODEL_DIR = Path(__file__).resolve().parents[1] / "models" / "versions" / "v1.1.0"
state: dict = {}


def load_artifacts() -> None:
    model_path, meta_path = MODEL_DIR / "model.pkl", MODEL_DIR / "metadata.json"
    if not (model_path.exists() and meta_path.exists()):
        raise RuntimeError("v1.1.0 artifacts missing. Run: python -m src.train_v110")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if hashlib.sha256(model_path.read_bytes()).hexdigest() != meta["model_sha256"]:
        raise RuntimeError("model.pkl does not match metadata.json (checksum mismatch).")
    state.update(model=joblib.load(model_path), meta=meta)
    logger.info("Loaded model v%s", meta["model_version"])


@asynccontextmanager
async def lifespan(_: FastAPI):
    load_artifacts()
    yield


app = FastAPI(title="Ames Real Estate Price Prediction API", version="1.1.0", lifespan=lifespan)


@app.middleware("http")
async def monitor(request: Request, call_next):
    if request.url.path != "/predict" or request.method != "POST":
        return await call_next(request)
    request.state.log = {"request_id": str(uuid.uuid4())}
    start, status = time.perf_counter(), 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:  # also records 422 and 500 responses
        monitoring.record({
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "model_version": state.get("meta", {}).get("model_version"),
            "status_code": status,
            "latency_ms": round((time.perf_counter() - start) * 1000, 2),
            **request.state.log,
        })


def validate(supplied: dict) -> tuple[dict, list[str], list[str]]:
    meta = state["meta"]
    unknown = sorted(set(supplied) - set(meta["features"]))
    if unknown:
        raise ValueError(f"Unknown feature(s): {unknown}")
    row, missing, warnings = {}, [], []
    for name in meta["features"]:
        value = supplied.get(name)
        if value is None or (isinstance(value, str) and not value.strip()):
            missing.append(name)
            row[name] = float("nan")
        elif name in meta["numeric_ranges"]:
            if isinstance(value, bool):
                raise ValueError(f"{name} must be a number.")
            number = float(value)
            low, high = meta["numeric_ranges"][name]
            if not math.isfinite(number) or not low <= number <= high:
                raise ValueError(f"{name} must be between {low} and {high}.")
            seen_low, seen_high = meta["training_ranges"][name]
            if not seen_low <= number <= seen_high:
                warnings.append(f"{name} is outside the training range {seen_low:g}-{seen_high:g}.")
            row[name] = number
        else:
            text = str(value).strip()
            if text not in meta["categories"][name]:
                raise ValueError(f"{name} has unknown value {text!r}.")
            row[name] = text
    if len(missing) == len(meta["features"]):
        raise ValueError("At least one feature must have a value.")
    return row, missing, warnings


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok", model_loaded="model" in state,
                          model_version=state.get("meta", {}).get("model_version"))


@app.get("/model-info")
def model_info() -> dict:
    meta = state["meta"]
    keys = ("model_name", "model_version", "trained_at_utc", "features", "categories", "numeric_ranges")
    return {k: meta[k] for k in keys}


@app.get("/monitoring/summary")
def monitoring_summary() -> dict:
    return monitoring.summary()


@app.post("/predict", response_model=PredictionResponse)
def predict(body: PredictionRequest, request: Request) -> PredictionResponse:
    log = request.state.log
    try:
        row, missing, warnings = validate(body.features)
    except (TypeError, ValueError, OverflowError) as exc:
        log["error"] = str(exc)
        raise HTTPException(422, detail=f"Invalid input: {exc}") from exc
    log.update(features={k: v for k, v in body.features.items()}, missing_features=missing,
               warnings=warnings)
    try:
        frame = pd.DataFrame([row], columns=state["meta"]["features"])
        price = float(state["model"].predict(frame)[0])
        if not math.isfinite(price):
            raise ValueError("non-finite prediction")
    except Exception as exc:
        logger.exception("Prediction failed")
        log["error"] = type(exc).__name__
        raise HTTPException(500, detail="Prediction failed. Check server logs.") from exc
    log["prediction_usd"] = round(price, 2)
    return PredictionResponse(
        predicted_sale_price_usd=round(price, 2),
        note="Historical Ames, Iowa estimate; not a formal appraisal or a current market quote.",
        model_version=state["meta"]["model_version"], request_id=log["request_id"],
        missing_features=missing, defaulted_feature_count=len(missing), warnings=warnings)
