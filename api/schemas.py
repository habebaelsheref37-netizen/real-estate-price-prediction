from typing import Any
from pydantic import BaseModel, Field


class PredictionRequest(BaseModel):
    features: dict[str, Any] = Field(
        ...,
        min_length=1,
        description="Property features. A practical subset is accepted; omitted features use documented training-set defaults.",
        examples=[{"Neighborhood": "NAmes", "Overall Qual": 7, "Gr Liv Area": 1800, "Year Built": 2005}],
    )


class PredictionResponse(BaseModel):
    predicted_sale_price_usd: float
    currency: str = "USD"
    note: str
    defaulted_feature_count: int


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
