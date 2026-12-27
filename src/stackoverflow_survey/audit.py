"""Helpers for the model-convergence audit: raw encodings and paired CV."""

from typing import Iterable, List

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def encode_column(series: pd.Series, min_count: int = 50) -> pd.DataFrame:
    """Encode one raw survey column with as little interpretation as possible.

    Numeric columns pass through; single- and multi-select columns become 0/1
    indicators for every option chosen at least `min_count` times. Respondents
    who did not answer stay NaN, so "not asked" never becomes "No".
    """
    name = str(series.name)
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(float).to_frame()

    answered = series.dropna().astype(str)
    is_multi = answered.str.contains(";").mean() > 0.05
    options = answered.str.split(";").explode() if is_multi else answered
    counts = options.value_counts()
    keep = counts[counts >= min_count].index

    chosen = series.fillna("").astype(str)
    chosen = chosen.str.split(";").map(set) if is_multi else chosen.map(lambda v: {v})
    encoded = {
        f"{name}={option}": chosen.map(lambda s, o=option: float(o in s)).where(
            series.notna()
        )
        for option in keep
    }
    return pd.DataFrame(encoded, index=series.index)


def encode_columns(df: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    """Apply `encode_column` to several columns and concatenate the results."""
    frames: List[pd.DataFrame] = [encode_column(df[c]) for c in columns]
    return pd.concat(frames, axis=1)


def audit_logistic() -> BaseEstimator:
    """Regularised logistic regression with imputation fit inside each fold."""
    return make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True),
        StandardScaler(),
        LogisticRegression(alpha=100.0, max_iter=3000),
    )


def audit_lightgbm() -> BaseEstimator:
    """Conservative LightGBM; handles NaN natively."""
    return LGBMClassifier(
        n_estimators=400,
        learning_rate=0.015,
        num_leaves=15,
        min_child_samples=80,
        colsample_bytree=0.4,
        subsample=0.8,
        subsample_freq=1,
        reg_lambda=10,
        random_state=0,
        verbose=-1,
    )


def repeated_cv_auc(
    features: pd.DataFrame,
    y: pd.Series,
    estimator: BaseEstimator,
    n_splits: int = 5,
    n_repeats: int = 3,
    random_state: int = 1,
) -> np.ndarray:
    """ROC-AUC per fold on identical folds, so feature sets can be paired."""
    cv = RepeatedStratifiedKFold(
        n_splits=n_splits, n_repeats=n_repeats, random_state=random_state
    )
    # positional names: survey options contain characters LightGBM rejects
    matrix = features.set_axis([f"f{i}" for i in range(features.shape[1])], axis=1)
    return cross_val_score(estimator, matrix, y, cv=cv, scoring="roc_auc")
