"""Unit tests for Phase 6 model saving, loading, and payload inference."""

import joblib
import numpy as np
import pandas as pd
import pytest

from stackoverflow_survey.preprocessing import (
    BINARY_SIGNAL_FEATURES,
    MULTISELECT_FEATURES,
    NOMINAL_FEATURES,
    NUMERIC_FEATURES,
)
from stackoverflow_survey.serving import (
    FEATURE_COLUMNS,
    REQUIRED_ARTIFACT_KEYS,
    export_deployment_artifact,
    load_deployment_artifact,
    predict_from_payload,
)


def _make_synthetic_happiness_frame(n: int = 80, seed: int = 42):
    rng = np.random.default_rng(seed)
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
    y = pd.Series(
        (X["work_exp"] + X["ai_sentiment_ord"] > 10.0).astype(int), name="y_happy"
    )
    return X, y


def test_export_and_load_deployment_artifact_roundtrip(tmp_path):
    X, y = _make_synthetic_happiness_frame()
    out_path = tmp_path / "deploy.joblib"

    saved = export_deployment_artifact(
        X,
        y,
        output_path=out_path,
        threshold=0.49,
        rare_min_count=2,
        multiselect_top_k=2,
    )
    loaded = load_deployment_artifact(out_path)

    assert out_path.exists()
    assert set(REQUIRED_ARTIFACT_KEYS).issubset(loaded.keys())
    assert loaded["threshold"] == 0.49
    assert loaded["feature_columns"] == FEATURE_COLUMNS
    assert 0.0 <= loaded["baseline_score"] <= 1.0
    assert set(loaded["categorical_options"].keys()) == set(NOMINAL_FEATURES)
    assert loaded["created_at_utc"] == saved["created_at_utc"]


def test_load_deployment_artifact_errors_on_missing_file_or_keys(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_deployment_artifact(tmp_path / "missing.joblib")

    bad_path = tmp_path / "incomplete.joblib"
    joblib.dump({"model_name": "incomplete"}, bad_path)
    with pytest.raises(ValueError, match="missing required keys"):
        load_deployment_artifact(bad_path)


def test_load_deployment_artifact_warns_on_version_mismatch(tmp_path):
    X, y = _make_synthetic_happiness_frame()
    out_path = tmp_path / "deploy_old.joblib"
    art = export_deployment_artifact(
        X, y, output_path=out_path, rare_min_count=2, multiselect_top_k=2
    )
    art["sklearn_version"] = "0.0.0"
    joblib.dump(art, out_path)

    with pytest.warns(UserWarning, match="scikit-learn 0.0.0"):
        load_deployment_artifact(out_path)


def test_predict_from_payload_empty_matches_baseline(tmp_path):
    X, y = _make_synthetic_happiness_frame()
    out_path = tmp_path / "deploy.joblib"
    export_deployment_artifact(
        X, y, output_path=out_path, rare_min_count=2, multiselect_top_k=2
    )
    art = load_deployment_artifact(out_path)

    res_empty = predict_from_payload(art, {})
    res_none = predict_from_payload(art, None)

    assert res_empty["happy_score"] == round(art["baseline_score"], 4)
    assert res_empty["delta_vs_baseline_pp"] == 0.0
    assert res_empty == res_none


def test_predict_from_payload_overrides_and_rejects_unknown_keys(tmp_path):
    X, y = _make_synthetic_happiness_frame()
    out_path = tmp_path / "deploy.joblib"
    export_deployment_artifact(
        X, y, output_path=out_path, rare_min_count=2, multiselect_top_k=2
    )
    art = load_deployment_artifact(out_path)

    res = predict_from_payload(art, {"work_exp": 9.5, "JobEase": "Option A"})
    assert 0.0 <= res["happy_score"] <= 1.0
    assert isinstance(res["predicted_happy"], bool)
    assert res["predicted_label"] in ("Happy", "Not Happy")
    assert res["applied_overrides"] == {"work_exp": 9.5, "JobEase": "Option A"}

    with pytest.raises(ValueError, match="Unknown feature key"):
        predict_from_payload(art, {"nonexistent_feature": 123})
