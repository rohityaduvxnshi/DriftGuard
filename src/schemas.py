"""Pydantic v2 request/response models for the serving API.

The request carries the full feature vector the model needs — including the
lag/rolling features. In a real streaming system a feature store would compute
those from recent history; here the caller supplies them (dataset is historical).
Field bounds reject obviously-malformed payloads with a 422.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class PredictionRequest(BaseModel):
    # calendar
    season: int = Field(..., ge=1, le=4, description="1 winter .. 4 fall")
    yr: int = Field(..., ge=0, description="0=2011, 1=2012")
    mnth: int = Field(..., ge=1, le=12)
    hr: int = Field(..., ge=0, le=23)
    holiday: int = Field(..., ge=0, le=1)
    weekday: int = Field(..., ge=0, le=6)
    workingday: int = Field(..., ge=0, le=1)
    weathersit: int = Field(..., ge=1, le=4)
    # weather (dataset-normalized to [0,1])
    temp: float = Field(..., ge=0)
    atemp: float = Field(..., ge=0)
    hum: float = Field(..., ge=0)
    windspeed: float = Field(..., ge=0)
    # engineered history features (non-negative counts)
    lag_1: float = Field(..., ge=0)
    lag_24: float = Field(..., ge=0)
    lag_168: float = Field(..., ge=0)
    roll_mean_24: float = Field(..., ge=0)
    roll_std_24: float = Field(..., ge=0)

    model_config = {
        "json_schema_extra": {
            "example": {
                "season": 3, "yr": 1, "mnth": 9, "hr": 17, "holiday": 0,
                "weekday": 1, "workingday": 1, "weathersit": 1,
                "temp": 0.62, "atemp": 0.60, "hum": 0.55, "windspeed": 0.19,
                "lag_1": 300.0, "lag_24": 420.0, "lag_168": 400.0,
                "roll_mean_24": 210.5, "roll_std_24": 150.2,
            }
        }
    }


class PredictionResponse(BaseModel):
    predicted_cnt: float
    model_name: str
    latency_ms: float


class BatchPredictionRequest(BaseModel):
    items: list[PredictionRequest] = Field(..., min_length=1)


class BatchPredictionResponse(BaseModel):
    predictions: list[float]
    count: int
    latency_ms: float


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_name: str
    n_features: int
