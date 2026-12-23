"""Model persistence, validation, and payload inference for Phase 6 deployment."""

import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import lightgbm
import pandas as pd
import sklearn
from lightgbm import LGBMClassifier
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from stackoverflow_survey.config import DATA_RAW_2026, ROOT
from stackoverflow_survey.data import load_survey_data
from stackoverflow_survey.evaluation import build_baseline_persona
from stackoverflow_survey.features import (
    build_happiness_dataset,
    engineer_happiness_features,
)
from stackoverflow_survey.modeling import load_model_artifact, save_model_artifact
from stackoverflow_survey.preprocessing import (
    BINARY_SIGNAL_FEATURES,
    MULTISELECT_FEATURES,
    NOMINAL_FEATURES,
    NUMERIC_FEATURES,
    build_happiness_preprocessor,
    split_happiness_data,
)

DEFAULT_MODEL_NAME: str = "LightGBM (leaves=15, min_child=40)"
DEFAULT_THRESHOLD: float = 0.49
DEFAULT_DEPLOY_PATH: Path = ROOT / "models" / "happiness_model_deploy.joblib"

FEATURE_COLUMNS: List[str] = (
    NUMERIC_FEATURES + BINARY_SIGNAL_FEATURES + NOMINAL_FEATURES + MULTISELECT_FEATURES
)

REQUIRED_ARTIFACT_KEYS: Tuple[str, ...] = (
    "model_name",
    "pipeline",
    "threshold",
    "baseline_persona",
    "baseline_score",
    "feature_columns",
    "categorical_options",
    "created_at_utc",
    "sklearn_version",
    "lightgbm_version",
)


def build_best_lgbm_pipeline(
    random_state: int = 42,
    scale_numeric: bool = True,
    rare_min_count: int = 50,
    multiselect_top_k: int = 10,
) -> Pipeline:
    """Build the locked Phase 4 LightGBM pipeline with leak-free preprocessing."""
    preprocessor = build_happiness_preprocessor(
        scale_numeric=scale_numeric,
        rare_min_count=rare_min_count,
        multiselect_top_k=multiselect_top_k,
    )
    model = LGBMClassifier(
        n_estimators=300,
        learning_rate=0.04,
        num_leaves=15,
        min_child_samples=40,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.7,
        reg_lambda=5.0,
        class_weight="balanced",
        n_jobs=-1,
        random_state=random_state,
        verbose=-1,
    )
    return Pipeline([("preprocessor", preprocessor), ("model", model)])


def _extract_categorical_options(
    X_ref: pd.DataFrame,
    max_items: int = 20,
) -> Dict[str, List[str]]:
    """Extract frequency-ordered valid category strings per nominal column."""
    options: Dict[str, List[str]] = {}
    for col in NOMINAL_FEATURES:
        if col not in X_ref.columns:
            options[col] = []
            continue
        counts = X_ref[col].dropna().astype(str).value_counts()
        cats = [c for c in counts.index.tolist() if c not in ("Missing", "Other")]
        options[col] = cats[:max_items]
    return options


def export_deployment_artifact(
    X_fit: pd.DataFrame,
    y_fit: Optional[pd.Series] = None,
    output_path: Path = DEFAULT_DEPLOY_PATH,
    pipeline: Optional[Pipeline] = None,
    threshold: float = DEFAULT_THRESHOLD,
    model_name: str = DEFAULT_MODEL_NAME,
    random_state: int = 42,
    rare_min_count: int = 50,
    multiselect_top_k: int = 10,
) -> Dict[str, Any]:
    """Fit (or package) the best model with baseline defaults and save to disk.

    Parameters
    ----------
    X_fit : pd.DataFrame
        Engineered training feature DataFrame (`X_train + X_val`) containing all
        46 `FEATURE_COLUMNS`.
    y_fit : pd.Series, optional
        Binary target (`y_happy`). Required when `pipeline` is `None`.
    output_path : Path, default `models/happiness_model_deploy.joblib`
        Destination path for the git-ignored joblib artifact.
    pipeline : Pipeline, optional
        Already-fitted pipeline to package without refitting.
    threshold : float, default 0.49
        Validation-selected decision threshold in `[0.0, 1.0]`.
    model_name : str
        Human-readable model identifier.
    random_state : int, default 42
        Random seed used when fitting a fresh pipeline.
    rare_min_count : int, default 50
        Minimum category count for `RareCategoryGrouper` when fitting fresh.
    multiselect_top_k : int, default 10
        Top-K items for `MultiSelectTopKEncoder` when fitting fresh.

    Returns
    -------
    Dict[str, Any]
        The persisted deployment artifact dictionary.
    """
    missing_cols = [c for c in FEATURE_COLUMNS if c not in X_fit.columns]
    if missing_cols:
        raise ValueError(f"X_fit is missing required feature columns: {missing_cols}")

    if not (0.0 <= float(threshold) <= 1.0):
        raise ValueError(f"threshold must be in [0.0, 1.0], got {threshold}")

    X_ref = X_fit[FEATURE_COLUMNS].copy()

    if pipeline is None:
        if y_fit is None:
            raise ValueError("y_fit must be provided when pipeline is None.")
        fitted_pipe = build_best_lgbm_pipeline(
            random_state=random_state,
            rare_min_count=rare_min_count,
            multiselect_top_k=multiselect_top_k,
        )
        fitted_pipe.fit(X_ref, y_fit)
    else:
        check_is_fitted(pipeline)
        fitted_pipe = pipeline

    baseline_df = build_baseline_persona(X_ref)
    baseline_persona = baseline_df.iloc[0].to_dict()
    baseline_score = float(fitted_pipe.predict_proba(baseline_df)[:, 1][0])

    artifact: Dict[str, Any] = {
        "model_name": model_name,
        "pipeline": fitted_pipe,
        "threshold": float(threshold),
        "baseline_persona": baseline_persona,
        "baseline_score": round(baseline_score, 6),
        "feature_columns": list(FEATURE_COLUMNS),
        "categorical_options": _extract_categorical_options(X_ref),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "sklearn_version": sklearn.__version__,
        "lightgbm_version": lightgbm.__version__,
    }

    save_model_artifact(artifact, Path(output_path))
    return artifact


def load_deployment_artifact(
    path: Path = DEFAULT_DEPLOY_PATH,
) -> Dict[str, Any]:
    """Load and validate a saved Phase 6 deployment artifact from disk."""
    artifact_path = Path(path)
    if not artifact_path.exists():
        raise FileNotFoundError(
            f"Deployment model artifact not found at '{artifact_path}'. "
            "Regenerate it by running: "
            "PYTHONPATH=src uv run python -m stackoverflow_survey.serving"
        )

    artifact = load_model_artifact(artifact_path)
    if not isinstance(artifact, dict):
        raise ValueError("Loaded deployment artifact must be a dictionary.")

    missing_keys = [k for k in REQUIRED_ARTIFACT_KEYS if k not in artifact]
    if missing_keys:
        raise ValueError(
            f"Deployment artifact is missing required keys: {missing_keys}"
        )

    if not hasattr(artifact["pipeline"], "predict_proba"):
        raise ValueError("Artifact 'pipeline' must expose predict_proba().")

    if not (0.0 <= float(artifact["threshold"]) <= 1.0):
        raise ValueError(f"Invalid artifact threshold: {artifact['threshold']}")

    if artifact["sklearn_version"] != sklearn.__version__:
        warnings.warn(
            f"Artifact was saved with scikit-learn {artifact['sklearn_version']}, "
            f"but current environment has {sklearn.__version__}.",
            UserWarning,
            stacklevel=2,
        )
    if artifact["lightgbm_version"] != lightgbm.__version__:
        warnings.warn(
            f"Artifact was saved with lightgbm {artifact['lightgbm_version']}, "
            f"but current environment has {lightgbm.__version__}.",
            UserWarning,
            stacklevel=2,
        )

    return artifact


def predict_from_payload(
    artifact: Dict[str, Any],
    payload: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Score a partial developer feature payload against the saved deployment bundle.

    Unspecified features inherit the median/mode `baseline_persona` saved inside
    the artifact.
    """
    overrides = dict(payload or {})
    feature_cols: List[str] = list(artifact["feature_columns"])
    unknown_keys = sorted(set(overrides) - set(feature_cols))
    if unknown_keys:
        raise ValueError(f"Unknown feature key(s) in payload: {unknown_keys}")

    merged = dict(artifact["baseline_persona"])
    merged.update(overrides)
    row_df = pd.DataFrame([merged], columns=feature_cols)

    raw_prob = float(artifact["pipeline"].predict_proba(row_df)[:, 1][0])
    threshold = float(artifact["threshold"])
    baseline_score = float(artifact["baseline_score"])
    predicted_happy = bool(raw_prob >= threshold)

    return {
        "happy_score": round(raw_prob, 4),
        "predicted_happy": predicted_happy,
        "predicted_label": "Happy" if predicted_happy else "Not Happy",
        "threshold": round(threshold, 4),
        "baseline_score": round(baseline_score, 4),
        "delta_vs_baseline_pp": round((raw_prob - baseline_score) * 100.0, 2),
        "applied_overrides": overrides,
        "model_name": str(artifact["model_name"]),
    }


def export_from_survey_csv(
    raw_dir: Path = DATA_RAW_2026,
    output_path: Path = DEFAULT_DEPLOY_PATH,
) -> Dict[str, Any]:
    """Regenerate the deployment artifact end-to-end from the 2026 survey CSV."""
    df_raw = load_survey_data(raw_dir)
    X_raw, targets = build_happiness_dataset(df_raw)
    X_eng = engineer_happiness_features(X_raw)
    X_train, X_val, _, y_train, y_val, _ = split_happiness_data(
        X_eng, targets, val_size=0.2, test_size=0.2, random_state=42
    )
    X_train_val = pd.concat([X_train, X_val], axis=0)
    y_train_val = pd.concat([y_train["y_happy"], y_val["y_happy"]], axis=0)
    return export_deployment_artifact(
        X_fit=X_train_val,
        y_fit=y_train_val,
        output_path=output_path,
        threshold=DEFAULT_THRESHOLD,
        model_name=DEFAULT_MODEL_NAME,
    )


if __name__ == "__main__":
    art = export_from_survey_csv()
    print(
        f"Saved deployment artifact to {DEFAULT_DEPLOY_PATH} | "
        f"model={art['model_name']} | threshold={art['threshold']} | "
        f"baseline_score={art['baseline_score']:.4f}"
    )
