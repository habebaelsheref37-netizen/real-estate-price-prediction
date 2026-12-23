from typing import Any
from pydantic import BaseModel, ConfigDict, Field


class PredictionRequest(BaseModel):
    features: dict[str, Any] = Field(
        ..., min_length=1,
        description="Any of the 15 model features. Missing or null values are imputed.",
        examples=[{"Neighborhood": "NAmes", "Overall Qual": 7, "Gr Liv Area": 1800, "Year Built": 2005}],
    )


class PredictionResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    predicted_sale_price_usd: float
    currency: str = "USD"
    note: str
    model_version: str
    request_id: str
    missing_features: list[str]
    defaulted_feature_count: int
    warnings: list[str]


class HealthResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    status: str
    model_loaded: bool
    model_version: str | None = None
