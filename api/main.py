from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException

from .schemas import PredictionRequest, PredictionResponse, HealthResponse

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "final_model_pipeline.pkl"
DEFAULTS_PATH = ROOT / "models" / "feature_defaults.json"
METADATA_PATH = ROOT / "models" / "feature_metadata.json"

app = FastAPI(
    title="Ames Real Estate Price Prediction API",
    description="Historical Ames, Iowa house-price estimate using the saved preprocessing/model pipeline.",
    version="1.0.0",
)

pipeline = None
feature_defaults: dict[str, Any] = {}
feature_columns: list[str] = []
numeric_columns: set[str] = set()


@app.on_event("startup")
def load_artifacts() -> None:
    global pipeline, feature_defaults, feature_columns, numeric_columns
    missing = [p for p in (MODEL_PATH, DEFAULTS_PATH, METADATA_PATH) if not p.exists()]
    if missing:
        raise RuntimeError(
            "Model artifacts are missing. Execute notebooks 01–05 first. Missing: "
            + ", ".join(str(p) for p in missing)
        )
    pipeline = joblib.load(MODEL_PATH)
    feature_defaults = json.loads(DEFAULTS_PATH.read_text(encoding="utf-8"))
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    feature_columns = metadata["feature_columns"]
    numeric_columns = set(metadata["numeric_columns"])
    logger.info("Loaded model pipeline with %d features", len(feature_columns))


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok", model_loaded=pipeline is not None)


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest) -> PredictionResponse:
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Model is not loaded. Check startup logs and model artifacts.")
    supplied = request.features
    unknown = sorted(set(supplied) - set(feature_columns))
    if unknown:
        raise HTTPException(status_code=422, detail=f"Unknown feature(s): {unknown}")

    row = dict(feature_defaults)
    row.update(supplied)
    try:
        numeric_ranges = {
            "Overall Qual": (1, 10), "Overall Cond": (1, 10),
            "Year Built": (1800, 2026), "Year Remod/Add": (1800, 2026),
            "Gr Liv Area": (0, 20000), "Lot Area": (0, 500000),
            "Total Bsmt SF": (0, 10000), "Garage Cars": (0, 10),
            "Garage Area": (0, 5000), "Full Bath": (0, 20),
            "Half Bath": (0, 20), "Bedroom AbvGr": (0, 20),
            "Kitchen AbvGr": (0, 10), "Fireplaces": (0, 20),
        }
        for column in numeric_columns:
            value = row[column]
            if value is not None:
                numeric_value = float(value)
                if not math.isfinite(numeric_value):
                    raise ValueError(f"{column} must be a finite number.")
                if column in numeric_ranges:
                    lower, upper = numeric_ranges[column]
                    if not lower <= numeric_value <= upper:
                        raise ValueError(f"{column} must be between {lower} and {upper}.")
                row[column] = numeric_value
        for column in set(feature_columns) - numeric_columns:
            if row[column] is not None:
                row[column] = str(row[column])
        frame = pd.DataFrame([{col: row[col] for col in feature_columns}], columns=feature_columns)
        prediction = float(pipeline.predict(frame)[0])
        if not pd.notna(prediction):
            raise ValueError("Model returned a non-finite prediction.")
        return PredictionResponse(
            predicted_sale_price_usd=round(prediction, 2),
            currency="USD",
            note="Historical Ames, Iowa estimate; not a formal appraisal or a current market quote.",
            defaulted_feature_count=len(set(feature_columns) - set(supplied)),
        )
    except (TypeError, ValueError, KeyError) as exc:
        logger.exception("Invalid prediction input")
        raise HTTPException(status_code=422, detail=f"Invalid feature value: {exc}") from exc
    except Exception as exc:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail="Prediction failed. Check server logs.") from exc
