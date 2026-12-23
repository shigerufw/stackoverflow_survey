"""Model definitions, timed cross-validation, ablation, and artifact utilities."""

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from stackoverflow_survey.features import (
    MultiSelectTopKEncoder,
    RareCategoryGrouper,
)
from stackoverflow_survey.preprocessing import (
    BINARY_SIGNAL_FEATURES,
    MULTISELECT_FEATURES,
    NOMINAL_FEATURES,
    NUMERIC_FEATURES,
)

SUBJECTIVE_FRICTION_COLS: Tuple[str, ...] = (
    "JobEase",
    "JobDifficulty",
    "ai_helped_ease_job",
    "ai_caused_job_difficulty",
)


def get_candidate_models(
    scale_pos_weight: float = 3.49,
    random_state: int = 42,
) -> Dict[str, BaseEstimator]:
    """Return the 6 candidate classifiers for Phase 4 comparison.

    Parameters
    ----------
    scale_pos_weight : float, default 3.49
        Ratio of negative to positive examples (`n_neg / n_pos`) passed to
        XGBoost to handle class imbalance consistently with
        `class_weight="balanced"`.
    random_state : int, default 42
        Random seed for reproducibility.

    Returns
    -------
    Dict[str, BaseEstimator]
        Mapping of human-readable model name to unfitted estimator.
    """
    return {
        "Dummy (Majority)": DummyClassifier(strategy="most_frequent"),
        "LogisticRegression": LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=random_state,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=200,
            max_depth=14,
            min_samples_leaf=5,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=random_state,
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.05,
            max_depth=6,
            l2_regularization=1.0,
            class_weight="balanced",
            random_state=random_state,
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=31,
            subsample_for_bin=50000,
            reg_lambda=1.0,
            class_weight="balanced",
            n_jobs=-1,
            random_state=random_state,
            verbose=-1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            tree_method="hist",
            n_jobs=-1,
            random_state=random_state,
        ),
    }


def evaluate_models_on_val(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    preprocessor: ColumnTransformer,
    models: Dict[str, BaseEstimator],
) -> pd.DataFrame:
    """Fit each model on `X_train`/`y_train`, time it, and evaluate on `X_val`/`y_val`.

    Parameters
    ----------
    X_train, y_train : pd.DataFrame, pd.Series
        Training split.
    X_val, y_val : pd.DataFrame, pd.Series
        Validation split used for model selection and tuning.
    preprocessor : ColumnTransformer
        Unfitted preprocessing transformer (fit strictly on `X_train`).
    models : Dict[str, BaseEstimator]
        Candidate estimators to benchmark.

    Returns
    -------
    pd.DataFrame
        Validation benchmark table sorted by `val_roc_auc` descending, with
        exact `fit_time_sec` and `val_score_time_sec`.
    """
    rows: List[Dict[str, Any]] = []
    for name, estimator in models.items():
        pipe = Pipeline(
            [
                ("preprocessor", clone(preprocessor)),
                ("model", clone(estimator)),
            ]
        )
        t0 = time.perf_counter()
        pipe.fit(X_train, y_train)
        fit_sec = time.perf_counter() - t0

        t1 = time.perf_counter()
        val_prob = pipe.predict_proba(X_val)[:, 1]
        val_pred = pipe.predict(X_val)
        score_sec = time.perf_counter() - t1

        rows.append(
            {
                "model": name,
                "val_roc_auc": round(float(roc_auc_score(y_val, val_prob)), 4),
                "val_pr_auc": round(float(average_precision_score(y_val, val_prob)), 4),
                "val_accuracy": round(float(accuracy_score(y_val, val_pred)), 4),
                "val_precision": round(
                    float(precision_score(y_val, val_pred, zero_division=0)), 4
                ),
                "val_recall": round(
                    float(recall_score(y_val, val_pred, zero_division=0)), 4
                ),
                "val_f1": round(float(f1_score(y_val, val_pred, zero_division=0)), 4),
                "fit_time_sec": round(float(fit_sec), 3),
                "val_score_time_sec": round(float(score_sec), 3),
            }
        )

    return (
        pd.DataFrame(rows)
        .sort_values("val_roc_auc", ascending=False)
        .reset_index(drop=True)
    )


def evaluate_models_cv(
    X: pd.DataFrame,
    y: pd.Series,
    preprocessor: ColumnTransformer,
    models: Dict[str, BaseEstimator],
    cv_splits: int = 5,
    random_state: int = 42,
) -> pd.DataFrame:
    """Run timed Stratified K-Fold CV for every candidate model.

    Wraps each estimator inside a leak-free `Pipeline` (`preprocessor -> model`)
    so preprocessing is fit strictly inside every training fold, and records
    both mean per-fold fit/score times and total wall-clock CV time.

    Parameters
    ----------
    X : pd.DataFrame
        Engineered training feature DataFrame (`X_train`).
    y : pd.Series
        Binary training target (`y_train`).
    preprocessor : ColumnTransformer
        Unfitted preprocessing transformer.
    models : Dict[str, BaseEstimator]
        Candidate estimators to benchmark.
    cv_splits : int, default 5
        Number of stratified CV folds.
    random_state : int, default 42
        Random seed for `StratifiedKFold`.

    Returns
    -------
    pd.DataFrame
        Benchmark table sorted by `roc_auc_mean` descending, including timing
        columns (`fit_time_mean_sec`, `score_time_mean_sec`, `cv_total_time_sec`).
    """
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
    scoring = {
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
        "accuracy": "accuracy",
        "precision": make_scorer(precision_score, zero_division=0),
        "recall": make_scorer(recall_score, zero_division=0),
        "f1": make_scorer(f1_score, zero_division=0),
    }

    rows: List[Dict[str, Any]] = []
    for name, estimator in models.items():
        pipe = Pipeline(
            [
                ("preprocessor", clone(preprocessor)),
                ("model", clone(estimator)),
            ]
        )
        t0 = time.perf_counter()
        cv_res = cross_validate(
            pipe,
            X,
            y,
            cv=cv,
            scoring=scoring,
            n_jobs=1,
            return_train_score=False,
        )
        total_sec = time.perf_counter() - t0

        rows.append(
            {
                "model": name,
                "roc_auc_mean": round(float(np.mean(cv_res["test_roc_auc"])), 4),
                "roc_auc_std": round(float(np.std(cv_res["test_roc_auc"])), 4),
                "pr_auc_mean": round(float(np.mean(cv_res["test_pr_auc"])), 4),
                "accuracy_mean": round(float(np.mean(cv_res["test_accuracy"])), 4),
                "precision_mean": round(float(np.mean(cv_res["test_precision"])), 4),
                "recall_mean": round(float(np.mean(cv_res["test_recall"])), 4),
                "f1_mean": round(float(np.mean(cv_res["test_f1"])), 4),
                "fit_time_mean_sec": round(float(np.mean(cv_res["fit_time"])), 3),
                "score_time_mean_sec": round(float(np.mean(cv_res["score_time"])), 3),
                "cv_total_time_sec": round(float(total_sec), 2),
            }
        )

    return (
        pd.DataFrame(rows)
        .sort_values("roc_auc_mean", ascending=False)
        .reset_index(drop=True)
    )


def find_optimal_threshold(
    y_true: pd.Series,
    y_prob: np.ndarray,
    thresholds: Optional[np.ndarray] = None,
) -> Tuple[float, pd.DataFrame]:
    """Sweep probability thresholds on out-of-fold predictions to maximize F1.

    Parameters
    ----------
    y_true : pd.Series
        True binary labels.
    y_prob : np.ndarray
        Predicted positive-class probabilities.
    thresholds : np.ndarray, optional
        Candidate thresholds. Defaults to `np.linspace(0.15, 0.85, 71)`.

    Returns
    -------
    best_threshold : float
        Threshold maximizing F1 score.
    curve_df : pd.DataFrame
        Metrics (`threshold`, `accuracy`, `precision`, `recall`, `f1`) per
        threshold.
    """
    if thresholds is None:
        thresholds = np.linspace(0.15, 0.85, 71)

    records: List[Dict[str, float]] = []
    y_arr = np.asarray(y_true)
    for thr in thresholds:
        preds = (y_prob >= thr).astype(int)
        records.append(
            {
                "threshold": round(float(thr), 3),
                "accuracy": round(float(accuracy_score(y_arr, preds)), 4),
                "precision": round(
                    float(precision_score(y_arr, preds, zero_division=0)), 4
                ),
                "recall": round(float(recall_score(y_arr, preds, zero_division=0)), 4),
                "f1": round(float(f1_score(y_arr, preds, zero_division=0)), 4),
            }
        )

    curve_df = pd.DataFrame(records)
    best_idx = int(curve_df["f1"].idxmax())
    best_threshold = float(curve_df.loc[best_idx, "threshold"])
    return best_threshold, curve_df


def build_structural_only_preprocessor(
    scale_numeric: bool = True,
    rare_min_count: int = 50,
    multiselect_top_k: int = 10,
) -> ColumnTransformer:
    """Build a ColumnTransformer excluding subjective friction features.

    Excludes `JobEase`, `JobDifficulty`, `ai_helped_ease_job`, and
    `ai_caused_job_difficulty` so Phase 4 can measure pure structural workplace
    predictability alongside the full 263-feature pipeline.
    """
    bin_cols = [c for c in BINARY_SIGNAL_FEATURES if c not in SUBJECTIVE_FRICTION_COLS]
    nom_cols = [c for c in NOMINAL_FEATURES if c not in SUBJECTIVE_FRICTION_COLS]

    num_steps = [
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
    ]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), NUMERIC_FEATURES),
            (
                "bin",
                Pipeline(
                    [("imputer", SimpleImputer(strategy="constant", fill_value=0))]
                ),
                bin_cols,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("rare_grouper", RareCategoryGrouper(min_count=rare_min_count)),
                        (
                            "ohe",
                            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                        ),
                    ]
                ),
                nom_cols,
            ),
            (
                "ms",
                Pipeline([("top_k", MultiSelectTopKEncoder(top_k=multiselect_top_k))]),
                MULTISELECT_FEATURES,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def fit_and_time_pipeline(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> Tuple[Pipeline, float]:
    """Fit a scikit-learn pipeline and return `(fitted_pipeline, fit_time_sec)`."""
    t0 = time.perf_counter()
    pipeline.fit(X_train, y_train)
    elapsed = round(float(time.perf_counter() - t0), 3)
    return pipeline, elapsed


def compute_binary_metrics(
    y_true: pd.Series,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Compute standard binary classification metrics at a chosen threshold."""
    preds = (y_prob >= threshold).astype(int)
    return {
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "accuracy": round(float(accuracy_score(y_true, preds)), 4),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
    }


def save_model_artifact(artifact: Dict[str, Any], path: Path) -> Path:
    """Persist a trained model bundle with joblib."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, out_path)
    return out_path


def load_model_artifact(path: Path) -> Dict[str, Any]:
    """Load a persisted model bundle with joblib."""
    return joblib.load(Path(path))
