"""Unit tests for the FastAPI Developer Happiness serving endpoints."""

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from stackoverflow_survey.api import EXPOSED_NOMINAL_FIELDS, create_app
from stackoverflow_survey.preprocessing import (
    BINARY_SIGNAL_FEATURES,
    MULTISELECT_FEATURES,
    NOMINAL_FEATURES,
    NUMERIC_FEATURES,
)
from stackoverflow_survey.serving import FEATURE_COLUMNS, export_deployment_artifact


@pytest.fixture()
def api_client(tmp_path):
    rng = np.random.default_rng(7)
    n = 80
    data = {}
    for col in NUMERIC_FEATURES:
        data[col] = rng.uniform(0.0, 10.0, size=n)
    for col in BINARY_SIGNAL_FEATURES:
        data[col] = rng.integers(0, 2, size=n)
    for col in NOMINAL_FEATURES:
        data[col] = rng.choice(["Option A", "Option B", "Option C"], size=n)
    for col in MULTISELECT_FEATURES:
        data[col] = rng.choice(["Python;SQL", "TypeScript;Rust", "Python"], size=n)

    X = pd.DataFrame(data, columns=FEATURE_COLUMNS)
    y = pd.Series((X["work_exp"] > 5.0).astype(int), name="y_happy")
    out_path = tmp_path / "mock_deploy.joblib"
    export_deployment_artifact(
        X,
        y,
        output_path=out_path,
        threshold=0.49,
        rare_min_count=2,
        multiselect_top_k=2,
    )
    app = create_app(artifact_path=out_path)
    return TestClient(app)


def test_health_endpoint(api_client):
    resp = api_client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["threshold"] == 0.49
    assert 0.0 <= body["baseline_score"] <= 1.0


def test_schema_endpoint(api_client):
    resp = api_client.get("/schema")
    assert resp.status_code == 200
    body = resp.json()
    assert "example_payload" in body
    assert set(EXPOSED_NOMINAL_FIELDS).issubset(body["valid_categories"].keys())
    for cats in body["valid_categories"].values():
        assert "Missing" not in cats


def test_predict_empty_payload_returns_baseline(api_client):
    health = api_client.get("/health").json()
    resp = api_client.post("/predict", json={})
    assert resp.status_code == 200
    body = resp.json()
    assert body["happy_score"] == health["baseline_score"]
    assert body["delta_vs_baseline_pp"] == 0.0
    assert body["applied_overrides"] == {}


def test_predict_annual_comp_and_overrides(api_client):
    resp = api_client.post(
        "/predict",
        json={
            "annual_comp_usd": 250_000,
            "TechBudget": "Option A",
            "uses_ai_daily": 1,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["applied_overrides"]["log_comp_usd"] == pytest.approx(np.log1p(250_000))
    assert body["applied_overrides"]["reported_compensation"] == 1
    assert body["applied_overrides"]["TechBudget"] == "Option A"
    assert body["applied_overrides"]["uses_ai_daily"] == 1
    assert 0.0 <= body["happy_score"] <= 1.0


def test_predict_rejects_invalid_and_unknown_fields(api_client):
    bad_range = api_client.post("/predict", json={"annual_comp_usd": 500})
    assert bad_range.status_code == 422

    bad_extra = api_client.post("/predict", json={"unknown_col": "oops"})
    assert bad_extra.status_code == 422
