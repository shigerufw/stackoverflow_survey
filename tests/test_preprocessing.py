"""Unit tests for happiness feature engineering and preprocessing pipelines."""

import numpy as np
import pandas as pd

from stackoverflow_survey.features import (
    LEAKAGE_AND_DROP_COLS,
    MultiSelectTopKEncoder,
    RareCategoryGrouper,
    build_happiness_dataset,
    engineer_happiness_features,
)
from stackoverflow_survey.preprocessing import (
    build_happiness_preprocessor,
    split_happiness_data,
)


def _make_sample_df(n: int = 30) -> pd.DataFrame:
    """Create a synthetic survey DataFrame covering key 2026 columns."""
    rng = np.random.default_rng(42)
    jobsat_vals = [10, 9, 8, 7, 5, 3] * (n // 6)
    return pd.DataFrame(
        {
            "ResponseId": np.arange(1, n + 1),
            "JobSat": jobsat_vals,
            "JobSatComplacent": [
                "Burnout" if v in (7, 8) else np.nan for v in jobsat_vals
            ],
            "Compensation": [100000] * n,
            "Currency": ["USD"] * n,
            "ConvertedCompYearly": [
                120000.0 if i % 3 != 0 else np.nan for i in range(n)
            ],
            "WorkExp": rng.integers(1, 25, size=n).astype(float),
            "YearsCode": rng.integers(2, 30, size=n).astype(float),
            "ToolCount": rng.integers(1, 15, size=n).astype(float),
            "AIToolCount": [2.0 if i % 2 == 0 else np.nan for i in range(n)],
            "OrgSize": [
                (
                    "Just me - I am a freelancer, sole proprietor, etc."
                    if i % 3 == 0
                    else "10,000 or more employees"
                )
                for i in range(n)
            ],
            "Age": ["25-34 years old"] * n,
            "Education": ["Bachelor's degree (B.A., B.S., B.Eng., etc.)"] * n,
            "AIDaily": ["4+ hours/day" if i % 2 == 0 else np.nan for i in range(n)],
            "AISentiment": [
                "Very favorable" if i % 2 == 0 else np.nan for i in range(n)
            ],
            "AIComplex": [
                (
                    "Good, but not great at handling complex tasks"
                    if i % 2 == 0
                    else np.nan
                )
                for i in range(n)
            ],
            "ContextFreq": ["Sometimes" if i % 2 == 0 else np.nan for i in range(n)],
            "AISat_1": ["Greatly improved" if i % 2 == 0 else np.nan for i in range(n)],
            "AIImpact_1": ["Very useful" if i % 2 == 0 else np.nan for i in range(n)],
            "LLMAdmired": ["Anthropic" if i % 3 == 0 else np.nan for i in range(n)],
            "KnowMgmtAdmired": [np.nan] * n,
            "JobEaseAI_2": ["Yes" if i % 4 == 0 else np.nan for i in range(n)],
            "JobDifficultyAI_7": [np.nan] * n,
            "JobEaseAI_7": [np.nan] * n,
            "JobEase": ["Supportive teammates, managers, or mentors"] * n,
            "JobDifficulty": ["Unclear priorities or requirements"] * n,
            "TechBudget": [
                "Increased" if i % 2 == 0 else "Decreased" for i in range(n)
            ],
            "WorkSetting": ["Remote"] * n,
            "ICorPM": ["Individual contributor"] * n,
            "Employment": ["Employed"] * n,
            "CodeMain": ["I create code as a primary part of my job"] * n,
            "Role": ["Developer, full-stack"] * n,
            "Industry": ["Software development"] * n,
            "Country": [
                "United States of America" if i < 25 else "TinyLand" for i in range(n)
            ],
            "AIAvoid": [np.nan] * n,
            "AITrust": [np.nan] * n,
            "KnowAgentTrust": [np.nan] * n,
            "LearnAI": ["Yes, for work"] * n,
            "LanguagesHaveWorkedWith": [
                "Python;SQL" if i % 2 == 0 else "JavaScript;TypeScript"
                for i in range(n)
            ],
            "CloudPlatHaveWorkedWith": [
                "Amazon Web Services (AWS)" if i % 2 == 0 else np.nan for i in range(n)
            ],
            "DatabasesHaveWorkedWith": ["PostgreSQL"] * n,
            "LLMHaveWorkedWith": ["Anthropic;OpenAI"] * n,
            "AICodeAgentHaveWorkedWith": [
                "Claude Code" if i % 2 == 0 else np.nan for i in range(n)
            ],
            "ContextProblems": ["Missing docs;Outdated wiki"] * n,
        }
    )


def test_build_happiness_dataset_drops_leakage_and_null_targets() -> None:
    """Verify leakage columns are removed and target tiers match 2026 rules."""
    df = _make_sample_df(30)
    df.loc[0, "JobSat"] = np.nan

    X_raw, targets = build_happiness_dataset(df)
    assert len(X_raw) == 29
    assert len(targets) == 29
    for forbidden in LEAKAGE_AND_DROP_COLS:
        assert forbidden not in X_raw.columns

    assert set(targets["jobsat_tier"].unique()) == {"Happy", "Complacent", "Not Happy"}
    assert (targets["y_happy"] == (targets["job_sat"] >= 9).astype(int)).all()
    assert (targets["y_unhappy"] == (targets["job_sat"] <= 6).astype(int)).all()


def test_rare_category_grouper_handles_unseen_and_missing() -> None:
    """Verify RareCategoryGrouper learns frequent values strictly on fit."""
    train = pd.DataFrame({"Country": ["US", "US", "US", "RareA", np.nan]})
    test = pd.DataFrame({"Country": ["US", "UnseenCountry", np.nan]})

    grouper = RareCategoryGrouper(min_count=2)
    grouper.fit(train)
    out = grouper.transform(test)
    assert list(out["Country"]) == ["US", "Other", "Missing"]


def test_multiselect_topk_encoder_binary_output() -> None:
    """Verify MultiSelectTopKEncoder learns Top-K on train and outputs 0/1."""
    train = pd.DataFrame(
        {"LanguagesHaveWorkedWith": ["Python;SQL", "Python;JS", "Python", np.nan]}
    )
    test = pd.DataFrame({"LanguagesHaveWorkedWith": ["Python;Rust", np.nan]})
    enc = MultiSelectTopKEncoder(top_k=2)
    enc.fit(train)
    arr = enc.transform(test)
    assert arr.shape == (2, 2)
    assert arr[0, 0] == 1.0  # Python
    assert arr[1].sum() == 0.0  # NaN -> all zeros


def test_end_to_end_happiness_preprocessor_no_nans() -> None:
    """Verify feature engineering + 3-way split + preprocessor yields zero NaNs."""
    df = _make_sample_df(60)
    X_raw, targets = build_happiness_dataset(df)
    X_eng = engineer_happiness_features(X_raw)

    assert "reported_compensation" in X_eng.columns
    assert "ai_helped_ease_job" in X_eng.columns
    assert "mean_ai_sat_score" in X_eng.columns

    X_train, X_val, X_test, y_train, y_val, y_test = split_happiness_data(
        X_eng, targets, val_size=0.2, test_size=0.2, random_state=42
    )
    pre = build_happiness_preprocessor(rare_min_count=2, multiselect_top_k=3)
    X_train_t = pre.fit_transform(X_train)
    X_val_t = pre.transform(X_val)
    X_test_t = pre.transform(X_test)

    assert X_train_t.shape[0] == len(X_train)
    assert X_val_t.shape[0] == len(X_val)
    assert X_test_t.shape[0] == len(X_test)
    assert len(X_train) + len(X_val) + len(X_test) == len(X_eng)
    assert X_train_t.shape[1] == X_val_t.shape[1] == X_test_t.shape[1]
    assert not np.isnan(X_train_t).any()
    assert not np.isnan(X_val_t).any()
    assert not np.isnan(X_test_t).any()
    assert len(pre.get_feature_names_out()) == X_train_t.shape[1]
