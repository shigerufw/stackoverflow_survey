"""Leak-free preprocessing pipelines and stratified splitting for JobSat modeling."""

from typing import List, Tuple

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from stackoverflow_survey.features import (
    MultiSelectTopKEncoder,
    RareCategoryGrouper,
)

NUMERIC_FEATURES: List[str] = [
    "work_exp",
    "pre_career_coding_yrs",
    "tool_count",
    "ai_tool_count",
    "log_comp_usd",
    "org_size_ord",
    "age_ord",
    "education_ord",
    "ai_daily_ord",
    "ai_sentiment_ord",
    "ai_complex_ord",
    "context_freq_ord",
    "mean_ai_sat_score",
    "mean_ai_impact_score",
    "num_languages",
    "num_clouds",
    "num_databases",
    "num_ai_agents",
    "num_context_problems",
]

BINARY_SIGNAL_FEATURES: List[str] = [
    "reported_compensation",
    "uses_ai_daily",
    "answered_ai_block",
    "has_admired_llm",
    "has_admired_knowmgmt",
    "ai_helped_ease_job",
    "ai_caused_job_difficulty",
    "uses_big3_cloud",
    "uses_coding_agent",
]

NOMINAL_FEATURES: List[str] = [
    "JobEase",
    "JobDifficulty",
    "TechBudget",
    "WorkSetting",
    "ICorPM",
    "Employment",
    "CodeMain",
    "Role",
    "Industry",
    "Country",
    "AIAvoid",
    "AITrust",
    "KnowAgentTrust",
    "LearnAI",
]

MULTISELECT_FEATURES: List[str] = [
    "LanguagesHaveWorkedWith",
    "CloudPlatHaveWorkedWith",
    "LLMHaveWorkedWith",
    "AICodeAgentHaveWorkedWith",
]


def build_happiness_preprocessor(
    scale_numeric: bool = True,
    rare_min_count: int = 50,
    multiselect_top_k: int = 10,
) -> ColumnTransformer:
    """Build a leak-free ColumnTransformer for engineered JobSat features.

    Parameters
    ----------
    scale_numeric : bool, default True
        Whether to apply `StandardScaler` after median imputation (recommended
        for regularized linear models; harmless for tree models).
    rare_min_count : int, default 50
        Minimum training-set frequency before grouping a nominal category into
        `'Other'`.
    multiselect_top_k : int, default 10
        Number of top items to binary-encode per multi-select column.

    Returns
    -------
    ColumnTransformer
        Unfitted scikit-learn `ColumnTransformer` producing a dense float matrix.
    """
    num_steps = [
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
    ]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    numeric_pipe = Pipeline(num_steps)

    binary_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="constant", fill_value=0)),
        ]
    )

    nominal_pipe = Pipeline(
        [
            ("rare_grouper", RareCategoryGrouper(min_count=rare_min_count)),
            (
                "ohe",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )

    multiselect_pipe = Pipeline(
        [
            ("top_k", MultiSelectTopKEncoder(top_k=multiselect_top_k)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, NUMERIC_FEATURES),
            ("bin", binary_pipe, BINARY_SIGNAL_FEATURES),
            ("cat", nominal_pipe, NOMINAL_FEATURES),
            ("ms", multiselect_pipe, MULTISELECT_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def split_happiness_data(
    X: pd.DataFrame,
    targets: pd.DataFrame,
    val_size: float = 0.2,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
]:
    """Stratified 3-way split into Train / Validation / Test (default 60/20/20).

    Preserves exact 3-tier `JobSat` proportions (`Happy`, `Complacent`,
    `Not Happy`) across `X_train`/`y_train`, `X_val`/`y_val`, and
    `X_test`/`y_test`.

    Parameters
    ----------
    X : pd.DataFrame
        Engineered feature DataFrame.
    targets : pd.DataFrame
        Target DataFrame containing `jobsat_tier` (`Happy`, `Complacent`,
        `Not Happy`).
    val_size : float, default 0.2
        Fraction of total rows reserved for validation (`X_val`, `y_val`).
    test_size : float, default 0.2
        Fraction of total rows reserved for held-out test (`X_test`, `y_test`).
    random_state : int, default 42
        Random seed for reproducibility.

    Returns
    -------
    X_train, X_val, X_test, y_train, y_val, y_test : Tuple[pd.DataFrame, ...]
        Stratified train, validation, and held-out test splits.
    """
    stratify_col = (
        targets["jobsat_tier"]
        if "jobsat_tier" in targets.columns
        else targets["y_happy"]
    )
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X,
        targets,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_col,
    )

    val_fraction_of_remaining = val_size / (1.0 - test_size)
    stratify_rem = (
        y_train_val["jobsat_tier"]
        if "jobsat_tier" in y_train_val.columns
        else y_train_val["y_happy"]
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=val_fraction_of_remaining,
        random_state=random_state,
        stratify=stratify_rem,
    )
    return X_train, X_val, X_test, y_train, y_val, y_test
