"""Unit tests for stackoverflow_survey.modeling utilities."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline

from stackoverflow_survey.features import (
    build_happiness_dataset,
    engineer_happiness_features,
)
from stackoverflow_survey.modeling import (
    SUBJECTIVE_FRICTION_COLS,
    build_structural_only_preprocessor,
    compute_binary_metrics,
    evaluate_models_cv,
    evaluate_models_on_val,
    find_optimal_threshold,
    fit_and_time_pipeline,
    get_candidate_models,
    load_model_artifact,
    save_model_artifact,
)
from stackoverflow_survey.preprocessing import (
    build_happiness_preprocessor,
    split_happiness_data,
)
from tests.test_preprocessing import _make_sample_df


def test_get_candidate_models_includes_lgbm_and_xgb() -> None:
    """Verify all 6 expected model families are registered."""
    models = get_candidate_models(scale_pos_weight=3.5, random_state=42)
    expected = {
        "Dummy (Majority)",
        "LogisticRegression",
        "RandomForest",
        "HistGradientBoosting",
        "LightGBM",
        "XGBoost",
    }
    assert set(models.keys()) == expected


def test_evaluate_models_cv_records_timing_and_metrics() -> None:
    """Verify timed CV returns all expected metrics and non-negative timings."""
    df = _make_sample_df(60)
    X_raw, targets = build_happiness_dataset(df)
    X_eng = engineer_happiness_features(X_raw)
    pre = build_happiness_preprocessor(rare_min_count=2, multiselect_top_k=2)

    subset_models = {
        "Dummy": DummyClassifier(strategy="most_frequent"),
        "LightGBM": get_candidate_models()["LightGBM"],
        "XGBoost": get_candidate_models()["XGBoost"],
    }
    res = evaluate_models_cv(X_eng, targets["y_happy"], pre, subset_models, cv_splits=3)

    assert len(res) == 3
    for col in [
        "roc_auc_mean",
        "pr_auc_mean",
        "recall_mean",
        "f1_mean",
        "fit_time_mean_sec",
        "score_time_mean_sec",
        "cv_total_time_sec",
    ]:
        assert col in res.columns
    assert (res["fit_time_mean_sec"] >= 0).all()
    assert (res["cv_total_time_sec"] >= 0).all()


def test_evaluate_models_on_val_uses_train_val_split() -> None:
    """Verify train/val evaluation fits on X_train and scores on X_val."""
    df = _make_sample_df(60)
    X_raw, targets = build_happiness_dataset(df)
    X_eng = engineer_happiness_features(X_raw)
    X_train, X_val, _, y_train, y_val, _ = split_happiness_data(
        X_eng, targets, val_size=0.2, test_size=0.2, random_state=42
    )
    pre = build_happiness_preprocessor(rare_min_count=2, multiselect_top_k=2)
    subset = {
        "Dummy": DummyClassifier(strategy="most_frequent"),
        "LightGBM": get_candidate_models()["LightGBM"],
    }
    val_df = evaluate_models_on_val(
        X_train, y_train["y_happy"], X_val, y_val["y_happy"], pre, subset
    )
    assert len(val_df) == 2
    assert "val_roc_auc" in val_df.columns
    assert (val_df["fit_time_sec"] >= 0).all()


def test_structural_only_preprocessor_excludes_subjective_cols() -> None:
    """Verify subjective friction columns are excluded from structural ablation."""
    df = _make_sample_df(30)
    X_raw, _ = build_happiness_dataset(df)
    X_eng = engineer_happiness_features(X_raw)
    pre = build_structural_only_preprocessor(rare_min_count=2, multiselect_top_k=2)
    pre.fit(X_eng)
    out_names = list(pre.get_feature_names_out())
    for forbidden in SUBJECTIVE_FRICTION_COLS:
        assert not any(forbidden in name for name in out_names)


def test_find_optimal_threshold_and_artifact_roundtrip(tmp_path: Path) -> None:
    """Verify threshold sweep, fit timing, and joblib save/load roundtrip."""
    y_true = pd.Series([0, 0, 0, 1, 1, 1])
    y_prob = np.array([0.1, 0.2, 0.35, 0.6, 0.8, 0.9])
    best_thr, curve_df = find_optimal_threshold(y_true, y_prob)
    assert 0.35 <= best_thr <= 0.65
    assert "f1" in curve_df.columns

    metrics = compute_binary_metrics(y_true, y_prob, threshold=best_thr)
    assert metrics["roc_auc"] == 1.0
    assert metrics["f1"] == 1.0

    df = _make_sample_df(30)
    X_raw, targets = build_happiness_dataset(df)
    X_eng = engineer_happiness_features(X_raw)
    pipe = Pipeline(
        [
            (
                "pre",
                build_happiness_preprocessor(rare_min_count=2, multiselect_top_k=2),
            ),
            ("clf", DummyClassifier(strategy="most_frequent")),
        ]
    )
    fitted, fit_sec = fit_and_time_pipeline(pipe, X_eng, targets["y_happy"])
    assert fit_sec >= 0.0

    saved = save_model_artifact(
        {"pipeline": fitted, "fit_time_sec": fit_sec}, tmp_path / "m.joblib"
    )
    loaded = load_model_artifact(saved)
    assert loaded["fit_time_sec"] == fit_sec
