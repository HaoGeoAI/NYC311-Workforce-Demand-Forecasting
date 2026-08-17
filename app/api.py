import sys
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from nyc311_wfp.config import PATHS  # noqa: E402
from nyc311_wfp.modeling import load_artifact, score_frame  # noqa: E402


app = FastAPI(title="NYC311 Workforce Demand Forecasting API", version="0.1.0")
MODEL_BUNDLE: dict[str, Any] | None = None


class ForecastRequest(BaseModel):
    borough: str
    day_of_week: str
    hour: int = Field(ge=0, le=23)
    day_of_week_num: int = Field(ge=0, le=6)
    month: int = Field(ge=1, le=12)
    is_weekend: int = Field(ge=0, le=1)
    is_business_hour: int = Field(ge=0, le=1)
    is_morning_peak: int = Field(ge=0, le=1)
    is_evening_peak: int = Field(ge=0, le=1)
    is_month_start: int = Field(ge=0, le=1)
    is_month_end: int = Field(ge=0, le=1)
    lag_1h_request_count: float
    lag_2h_request_count: float
    lag_3h_request_count: float
    lag_24h_request_count: float
    lag_48h_request_count: float
    lag_168h_request_count: float
    rolling_mean_3h: float
    rolling_mean_24h: float
    rolling_std_24h: float
    rolling_std_168h: float
    lag_24h_phone_requests: float
    lag_24h_online_requests: float
    lag_24h_mobile_requests: float


def get_model_bundle() -> dict[str, Any]:
    global MODEL_BUNDLE
    if MODEL_BUNDLE is None:
        MODEL_BUNDLE = load_artifact(PATHS.artifact)
    return MODEL_BUNDLE


@app.get("/health")
def health() -> dict[str, str]:
    get_model_bundle()
    return {"status": "ok", "model_loaded": str(MODEL_BUNDLE is not None)}


@app.post("/predict")
def predict(request: ForecastRequest) -> dict[str, float]:
    try:
        model_bundle = get_model_bundle()
    except FileNotFoundError:
        raise HTTPException(status_code=503, detail="Model artifact is not loaded.")
    frame = pd.DataFrame([request.model_dump()])
    scored = score_frame(model_bundle, frame)
    return {"predicted_request_count": float(scored.loc[0, "predicted_request_count"])}
