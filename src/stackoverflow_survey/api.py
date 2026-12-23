"""FastAPI service exposing the saved 2026 Developer Happiness model."""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

from stackoverflow_survey.serving import (
    DEFAULT_DEPLOY_PATH,
    load_deployment_artifact,
    predict_from_payload,
)

EXPOSED_NOMINAL_FIELDS: Tuple[str, ...] = (
    "JobEase",
    "JobDifficulty",
    "TechBudget",
    "WorkSetting",
    "ICorPM",
    "Role",
    "Country",
)

NUMERIC_FIELD_RANGES: Dict[str, Dict[str, float]] = {
    "work_exp": {"min": 0.0, "max": 55.0},
    "annual_comp_usd": {"min": 1_000.0, "max": 500_000.0},
    "org_size_ord": {"min": 1.0, "max": 8.0},
    "ai_sentiment_ord": {"min": 1.0, "max": 5.0},
    "mean_ai_sat_score": {"min": -2.0, "max": 2.0},
    "mean_ai_impact_score": {"min": -1.0, "max": 2.0},
    "uses_ai_daily": {"min": 0.0, "max": 1.0},
}


class DeveloperProfileRequest(BaseModel):
    """Partial developer profile; omitted fields inherit the baseline persona."""

    model_config = ConfigDict(extra="forbid")

    JobEase: Optional[str] = None
    JobDifficulty: Optional[str] = None
    TechBudget: Optional[str] = None
    WorkSetting: Optional[str] = None
    ICorPM: Optional[str] = None
    Role: Optional[str] = None
    Country: Optional[str] = None
    work_exp: Optional[float] = Field(default=None, ge=0.0, le=55.0)
    annual_comp_usd: Optional[float] = Field(default=None, ge=1_000.0, le=500_000.0)
    org_size_ord: Optional[float] = Field(default=None, ge=1.0, le=8.0)
    ai_sentiment_ord: Optional[float] = Field(default=None, ge=1.0, le=5.0)
    mean_ai_sat_score: Optional[float] = Field(default=None, ge=-2.0, le=2.0)
    mean_ai_impact_score: Optional[float] = Field(default=None, ge=-1.0, le=2.0)
    uses_ai_daily: Optional[int] = Field(default=None, ge=0, le=1)


class HealthResponse(BaseModel):
    """Service liveness and loaded model metadata."""

    status: str
    model_name: str
    threshold: float
    baseline_score: float
    created_at_utc: str


class SchemaResponse(BaseModel):
    """Discoverable API schema with example request and valid options."""

    model_name: str
    threshold: float
    example_payload: Dict[str, Any]
    valid_categories: Dict[str, List[str]]
    numeric_ranges: Dict[str, Dict[str, float]]


class PredictResponse(BaseModel):
    """Prediction response from the locked Developer Happiness model."""

    happy_score: float
    predicted_happy: bool
    predicted_label: str
    threshold: float
    baseline_score: float
    delta_vs_baseline_pp: float
    applied_overrides: Dict[str, Any]
    model_name: str


def translate_request_to_overrides(
    request: DeveloperProfileRequest,
) -> Dict[str, Any]:
    """Translate user-friendly API fields into engineered `X_eng` feature overrides."""
    raw = request.model_dump(exclude_none=True)
    overrides: Dict[str, Any] = {}
    for key, val in raw.items():
        if key == "annual_comp_usd":
            overrides["log_comp_usd"] = float(np.log1p(val))
            overrides["reported_compensation"] = 1
        else:
            overrides[key] = val
    return overrides


def create_app(
    artifact_path: Optional[Union[str, Path]] = None,
    artifact: Optional[Dict[str, Any]] = None,
) -> FastAPI:
    """Create a FastAPI app serving the saved 2026 Developer Happiness artifact.

    Run locally via:
        PYTHONPATH=src uv run uvicorn stackoverflow_survey.api:create_app \\
            --factory --host 127.0.0.1 --port 8000
    """
    loaded_artifact = (
        artifact
        if artifact is not None
        else load_deployment_artifact(Path(artifact_path or DEFAULT_DEPLOY_PATH))
    )

    valid_categories: Dict[str, List[str]] = {
        col: list(loaded_artifact["categorical_options"].get(col, []))[:15]
        for col in EXPOSED_NOMINAL_FIELDS
    }
    example_payload: Dict[str, Any] = {
        "JobEase": "Supportive teammates, managers, or mentors",
        "JobDifficulty": "Nothing has made my job harder in the past 6 months",
        "TechBudget": "Increased",
        "WorkSetting": "Remote",
        "annual_comp_usd": 150_000,
        "ai_sentiment_ord": 4.0,
    }

    app = FastAPI(
        title="2026 Developer Happiness Predictor API",
        description=(
            "Serves the locked LightGBM model trained on the 2026 Stack Overflow "
            "Developer Survey (y_happy = JobSat >= 9, threshold = 0.49)."
        ),
        version="1.0.0",
    )

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            model_name=str(loaded_artifact["model_name"]),
            threshold=float(loaded_artifact["threshold"]),
            baseline_score=round(float(loaded_artifact["baseline_score"]), 4),
            created_at_utc=str(loaded_artifact["created_at_utc"]),
        )

    @app.get("/schema", response_model=SchemaResponse)
    def schema() -> SchemaResponse:
        return SchemaResponse(
            model_name=str(loaded_artifact["model_name"]),
            threshold=float(loaded_artifact["threshold"]),
            example_payload=example_payload,
            valid_categories=valid_categories,
            numeric_ranges=NUMERIC_FIELD_RANGES,
        )

    @app.post("/predict", response_model=PredictResponse)
    def predict(payload: DeveloperProfileRequest) -> PredictResponse:
        overrides = translate_request_to_overrides(payload)
        result = predict_from_payload(loaded_artifact, overrides)
        return PredictResponse(**result)

    return app
