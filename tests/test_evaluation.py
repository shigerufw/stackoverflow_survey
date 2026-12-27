"""Unit tests for Phase 5 held-out evaluation, interpretability, and scenarios."""

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from stackoverflow_survey.evaluation import (
    build_baseline_persona,
    compute_calibration_summary,
    compute_pdp_1d,
    compute_permutation_importance_table,
    evaluate_held_out_models,
    evaluate_subgroups,
    extract_logreg_odds_ratios,
    simulate_counterfactual_scenarios,
)


def _make_fitted_toy_pipeline():
    rng = np.random.default_rng(42)
    n = 300
    X = pd.DataFrame(
        {
            "work_exp": rng.uniform(1, 20, size=n),
            "ai_sentiment_ord": rng.choice([1.0, 2.0, 3.0, 4.0, 5.0], size=n),
            "WorkSetting": rng.choice(["Remote", "Hybrid", "In-person"], size=n),
            "TechBudget": rng.choice(
                ["Increased", "Stayed the same", "Decreased"], size=n
            ),
        }
    )
    logits = (
        -1.2
        + 0.12 * X["work_exp"]
        + 0.55 * (X["ai_sentiment_ord"] - 3.0)
        + np.where(X["TechBudget"] == "Increased", 0.9, 0.0)
        + np.where(X["WorkSetting"] == "Remote", 0.5, 0.0)
    )
    probs = 1.0 / (1.0 + np.exp(-logits))
    y = pd.Series((rng.random(n) < probs).astype(int), name="y_happy")

    pre = ColumnTransformer(
        [
            (
                "num",
                Pipeline([("imp", SimpleImputer()), ("sc", StandardScaler())]),
                ["work_exp", "ai_sentiment_ord"],
            ),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ["WorkSetting", "TechBudget"],
            ),
        ]
    )
    pipe = Pipeline(
        [("preprocessor", pre), ("model", LogisticRegression(max_iter=500))]
    )
    pipe.fit(X.iloc[:200], y.iloc[:200])
    return pipe, X.iloc[:200], X.iloc[200:], y.iloc[200:]


def test_evaluate_held_out_models_and_calibration():
    pipe, _, X_test, y_test = _make_fitted_toy_pipeline()
    metrics_df, probs_map = evaluate_held_out_models(
        {"LogReg": (pipe, 0.5)}, X_test, y_test
    )
    assert len(metrics_df) == 1
    assert metrics_df.loc[0, "test_roc_auc"] > 0.65
    assert set(["tp", "fp", "fn", "tn"]).issubset(metrics_df.columns)
    assert metrics_df.loc[0, "tp"] + metrics_df.loc[0, "fp"] + metrics_df.loc[
        0, "fn"
    ] + metrics_df.loc[0, "tn"] == len(y_test)

    cal = compute_calibration_summary(y_test, probs_map["LogReg"], n_bins=5)
    assert 0.0 <= cal["brier_score"] <= 1.0
    assert 0.0 <= cal["ece"] <= 1.0
    assert len(cal["curve_df"]) > 0


def test_evaluate_subgroups_filters_by_min_n():
    pipe, _, X_test, y_test = _make_fitted_toy_pipeline()
    probs = pipe.predict_proba(X_test)[:, 1]
    sub_df = evaluate_subgroups(
        X_test, y_test, probs, subgroup_col="WorkSetting", threshold=0.5, min_n=10
    )
    assert len(sub_df) == 3
    assert set(["subgroup", "n", "actual_happy_rate", "roc_auc", "f1"]).issubset(
        sub_df.columns
    )


def test_permutation_importance_logreg_odds_and_pdp():
    pipe, _, X_test, y_test = _make_fitted_toy_pipeline()
    perm_df = compute_permutation_importance_table(
        pipe, X_test, y_test, n_repeats=5, random_state=42
    )
    assert len(perm_df) == X_test.shape[1]
    assert perm_df.loc[0, "importance_mean"] > 0.0

    pos_df, neg_df = extract_logreg_odds_ratios(pipe, top_n=3)
    assert len(pos_df) == 3 and len(neg_df) == 3
    assert (pos_df["odds_ratio"] > 0).all()

    pdp_df = compute_pdp_1d(
        pipe, X_test, feature="ai_sentiment_ord", grid_values=[1.0, 3.0, 5.0]
    )
    assert len(pdp_df) == 3
    assert pdp_df.loc[2, "mean_prob"] > pdp_df.loc[0, "mean_prob"]


def test_baseline_persona_and_counterfactual_scenarios():
    pipe, X_train, _, _ = _make_fitted_toy_pipeline()
    base = build_baseline_persona(X_train)
    assert len(base) == 1
    assert list(base.columns) == list(X_train.columns)

    scenarios = {
        "High AI + Increased Budget": {
            "ai_sentiment_ord": 5.0,
            "TechBudget": "Increased",
            "WorkSetting": "Remote",
        },
        "Low AI + Decreased Budget": {
            "ai_sentiment_ord": 1.0,
            "TechBudget": "Decreased",
            "WorkSetting": "In-person",
        },
    }
    sim_df = simulate_counterfactual_scenarios(pipe, base, scenarios, threshold=0.5)
    assert len(sim_df) == 3
    assert sim_df.loc[0, "scenario"] == "Baseline Persona"
    assert sim_df.loc[1, "happy_prob"] > sim_df.loc[2, "happy_prob"]

    with pytest.raises(KeyError):
        simulate_counterfactual_scenarios(
            pipe, base, {"Invalid": {"nonexistent_col": 1}}
        )
