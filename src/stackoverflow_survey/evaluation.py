"""Held-out test evaluation, interpretability, and counterfactual utilities."""

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline


def evaluate_held_out_models(
    models_with_thresholds: Dict[str, Tuple[Pipeline, float]],
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    """Evaluate fitted pipelines once on the held-out `X_test` / `y_test` split.

    Parameters
    ----------
    models_with_thresholds : Dict[str, Tuple[Pipeline, float]]
        Mapping of display name to `(fitted_pipeline, decision_threshold)`.
    X_test : pd.DataFrame
        Held-out test features.
    y_test : pd.Series
        Held-out binary test labels (`y_happy`).

    Returns
    -------
    metrics_df : pd.DataFrame
        Test metrics table sorted by `test_roc_auc` descending.
    probs_map : Dict[str, np.ndarray]
        Mapping of model name to predicted positive-class probabilities.
    """
    rows: List[Dict[str, Any]] = []
    probs_map: Dict[str, np.ndarray] = {}
    y_arr = np.asarray(y_test)

    for name, (pipe, threshold) in models_with_thresholds.items():
        y_prob = pipe.predict_proba(X_test)[:, 1]
        y_pred = (y_prob >= threshold).astype(int)
        probs_map[name] = y_prob

        tn, fp, fn, tp = confusion_matrix(y_arr, y_pred, labels=[0, 1]).ravel()
        rows.append(
            {
                "model": name,
                "threshold": round(float(threshold), 3),
                "test_roc_auc": round(float(roc_auc_score(y_arr, y_prob)), 4),
                "test_pr_auc": round(float(average_precision_score(y_arr, y_prob)), 4),
                "test_brier": round(float(brier_score_loss(y_arr, y_prob)), 4),
                "test_accuracy": round(float(accuracy_score(y_arr, y_pred)), 4),
                "test_precision": round(
                    float(precision_score(y_arr, y_pred, zero_division=0)), 4
                ),
                "test_recall": round(
                    float(recall_score(y_arr, y_pred, zero_division=0)), 4
                ),
                "test_f1": round(float(f1_score(y_arr, y_pred, zero_division=0)), 4),
                "tp": int(tp),
                "fp": int(fp),
                "fn": int(fn),
                "tn": int(tn),
            }
        )

    metrics_df = (
        pd.DataFrame(rows)
        .sort_values("test_roc_auc", ascending=False)
        .reset_index(drop=True)
    )
    return metrics_df, probs_map


def compute_calibration_summary(
    y_true: pd.Series,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> Dict[str, Any]:
    """Compute reliability curve, Brier score, and Expected Calibration Error.

    Parameters
    ----------
    y_true : pd.Series
        True binary labels.
    y_prob : np.ndarray
        Predicted probabilities in `[0, 1]`.
    n_bins : int, default 10
        Number of quantile calibration bins.

    Returns
    -------
    Dict[str, Any]
        Dictionary with `brier_score`, `ece`, `mean_pred_prob`, `base_rate`,
        and `curve_df` (`prob_pred`, `prob_true`).
    """
    y_arr = np.asarray(y_true)
    prob_arr = np.asarray(y_prob, dtype=float)
    prob_true, prob_pred = calibration_curve(
        y_arr, prob_arr, n_bins=n_bins, strategy="quantile"
    )
    brier = float(brier_score_loss(y_arr, prob_arr))
    ece = float(np.mean(np.abs(prob_true - prob_pred)))

    return {
        "brier_score": round(brier, 4),
        "ece": round(ece, 4),
        "mean_pred_prob": round(float(np.mean(prob_arr)), 4),
        "base_rate": round(float(np.mean(y_arr)), 4),
        "curve_df": pd.DataFrame({"prob_pred": prob_pred, "prob_true": prob_true}),
    }


def evaluate_subgroups(
    X_test: pd.DataFrame,
    y_test: pd.Series,
    y_prob: np.ndarray,
    subgroup_col: str,
    threshold: float = 0.49,
    min_n: int = 100,
) -> pd.DataFrame:
    """Audit classification performance across subgroups of a categorical column.

    Parameters
    ----------
    X_test : pd.DataFrame
        Held-out test feature DataFrame containing `subgroup_col`.
    y_test : pd.Series
        True binary labels.
    y_prob : np.ndarray
        Predicted probabilities aligned with `X_test`.
    subgroup_col : str
        Column name to slice by.
    threshold : float, default 0.49
        Decision threshold for binary predictions.
    min_n : int, default 100
        Minimum subgroup row count to include in the audit table.

    Returns
    -------
    pd.DataFrame
        Per-subgroup metrics sorted by `n` descending.
    """
    frame = pd.DataFrame(
        {
            "group": X_test[subgroup_col].fillna("Missing").astype(str).to_numpy(),
            "y_true": np.asarray(y_test),
            "y_prob": np.asarray(y_prob, dtype=float),
        }
    )
    frame["y_pred"] = (frame["y_prob"] >= threshold).astype(int)

    rows: List[Dict[str, Any]] = []
    for grp, sub in frame.groupby("group"):
        if len(sub) < min_n:
            continue
        auc = (
            float(roc_auc_score(sub["y_true"], sub["y_prob"]))
            if sub["y_true"].nunique() == 2
            else np.nan
        )
        rows.append(
            {
                "subgroup": grp,
                "n": int(len(sub)),
                "actual_happy_rate": round(float(sub["y_true"].mean()), 4),
                "pred_happy_rate": round(float(sub["y_pred"].mean()), 4),
                "roc_auc": round(auc, 4) if not np.isnan(auc) else np.nan,
                "precision": round(
                    float(
                        precision_score(sub["y_true"], sub["y_pred"], zero_division=0)
                    ),
                    4,
                ),
                "recall": round(
                    float(recall_score(sub["y_true"], sub["y_pred"], zero_division=0)),
                    4,
                ),
                "f1": round(
                    float(f1_score(sub["y_true"], sub["y_pred"], zero_division=0)),
                    4,
                ),
            }
        )

    return pd.DataFrame(rows).sort_values("n", ascending=False).reset_index(drop=True)


def compute_permutation_importance_table(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    n_repeats: int = 10,
    random_state: int = 42,
    scoring: str = "roc_auc",
) -> pd.DataFrame:
    """Compute feature-level permutation importance on the held-out test set.

    Permuting columns at the `Pipeline` input level groups all one-hot and
    multi-select expansions back into their parent survey feature.
    """
    result = permutation_importance(
        pipeline,
        X_test,
        y_test,
        scoring=scoring,
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=1,
    )
    df = pd.DataFrame(
        {
            "feature": list(X_test.columns),
            "importance_mean": result.importances_mean,
            "importance_std": result.importances_std,
        }
    )
    return df.sort_values("importance_mean", ascending=False).reset_index(drop=True)


def extract_logreg_odds_ratios(
    logreg_pipeline: Pipeline,
    top_n: int = 12,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Extract top positive and negative directional log-odds from LogisticRegression.

    Parameters
    ----------
    logreg_pipeline : Pipeline
        Fitted `Pipeline([("preprocessor", ...), ("model", LogisticRegression)])`.
    top_n : int, default 12
        Number of strongest positive and negative drivers to return.

    Returns
    -------
    top_positive, top_negative : Tuple[pd.DataFrame, pd.DataFrame]
        DataFrames with `feature`, `coef`, and `odds_ratio`.
    """
    preprocessor = logreg_pipeline.named_steps["preprocessor"]
    model = logreg_pipeline.named_steps["model"]
    feature_names = preprocessor.get_feature_names_out()
    coefs = np.asarray(model.coef_).ravel()

    df = pd.DataFrame(
        {
            "feature": feature_names,
            "coef": coefs,
            "odds_ratio": np.exp(coefs),
        }
    )
    top_positive = (
        df.sort_values("coef", ascending=False).head(top_n).reset_index(drop=True)
    )
    top_negative = (
        df.sort_values("coef", ascending=True).head(top_n).reset_index(drop=True)
    )
    return top_positive, top_negative


def compute_pdp_1d(
    pipeline: Pipeline,
    X: pd.DataFrame,
    feature: str,
    grid_values: Optional[Sequence[Any]] = None,
    n_grid: int = 15,
) -> pd.DataFrame:
    """Compute 1D Partial Dependence of predicted `P(Happy)` over a feature grid.

    Works cleanly for numeric, ordinal, and categorical columns on raw/engineered
    DataFrames wrapped inside a `Pipeline`.
    """
    if grid_values is None:
        col = X[feature].dropna()
        unique_vals = sorted(col.unique())
        if len(unique_vals) <= n_grid:
            grid = unique_vals
        else:
            qs = np.linspace(0.05, 0.95, n_grid)
            grid = sorted(set(np.quantile(col.to_numpy(dtype=float), qs)))
    else:
        grid = list(grid_values)

    rows: List[Dict[str, Any]] = []
    X_work = X.copy()
    for val in grid:
        X_work[feature] = val
        probs = pipeline.predict_proba(X_work)[:, 1]
        rows.append(
            {
                "value": val,
                "mean_prob": round(float(np.mean(probs)), 4),
                "std_prob": round(float(np.std(probs)), 4),
            }
        )
    return pd.DataFrame(rows)


def build_baseline_persona(X_ref: pd.DataFrame) -> pd.DataFrame:
    """Construct a single-row median/mode baseline developer persona from `X_ref`."""
    row: Dict[str, Any] = {}
    for col in X_ref.columns:
        series = X_ref[col]
        if pd.api.types.is_numeric_dtype(series):
            row[col] = float(series.median())
        else:
            modes = series.dropna().mode()
            row[col] = modes.iloc[0] if len(modes) > 0 else np.nan
    return pd.DataFrame([row], columns=X_ref.columns)


def simulate_counterfactual_scenarios(
    pipeline: Pipeline,
    base_persona: pd.DataFrame,
    scenarios: Dict[str, Dict[str, Any]],
    threshold: float = 0.49,
) -> pd.DataFrame:
    """Score realistic counterfactual developer scenarios against a baseline persona.

    Parameters
    ----------
    pipeline : Pipeline
        Fitted classification pipeline.
    base_persona : pd.DataFrame
        Single-row DataFrame representing the baseline developer.
    scenarios : Dict[str, Dict[str, Any]]
        Mapping of scenario name to `{column: override_value}` dict.
    threshold : float, default 0.49
        Decision threshold for binary classification.

    Returns
    -------
    pd.DataFrame
        Scenario comparison table with `happy_prob`, `delta_pp`,
        `relative_lift_pct`, and `pred_happy`.
    """
    base_prob = float(pipeline.predict_proba(base_persona)[:, 1][0])
    rows: List[Dict[str, Any]] = [
        {
            "scenario": "Baseline Persona",
            "happy_prob": round(base_prob, 4),
            "delta_pp": 0.0,
            "relative_lift_pct": 0.0,
            "pred_happy": int(base_prob >= threshold),
        }
    ]

    for name, overrides in scenarios.items():
        persona = base_persona.copy()
        for col, val in overrides.items():
            if col not in persona.columns:
                raise KeyError(f"Unknown feature in scenario '{name}': {col}")
            persona.loc[persona.index[0], col] = val
        prob = float(pipeline.predict_proba(persona)[:, 1][0])
        delta_pp = (prob - base_prob) * 100.0
        rel_lift = ((prob / base_prob) - 1.0) * 100.0 if base_prob > 0 else np.nan
        rows.append(
            {
                "scenario": name,
                "happy_prob": round(prob, 4),
                "delta_pp": round(delta_pp, 2),
                "relative_lift_pct": round(rel_lift, 1),
                "pred_happy": int(prob >= threshold),
            }
        )

    return pd.DataFrame(rows)
