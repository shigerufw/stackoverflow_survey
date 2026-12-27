"""Feature engineering and custom scikit-learn transformers for JobSat modeling."""

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from stackoverflow_survey.data import count_multiselect_items

# Columns strictly excluded from X due to target leakage, ID, all-null, or redundancy
LEAKAGE_AND_DROP_COLS: Tuple[str, ...] = (
    "ResponseId",
    "JobSat",
    "JobSatComplacent",  # 100% deterministic leakage: non-null ONLY for JobSat 7-8
    "Compensation",
    "Currency",
    "JobDifficultyAI_8",
    "JobDifficultyAI_9",
    "JobDifficultyAI_10",
    "JobEaseAI_7",
    "JobEaseAI_9",
    "JobEaseAI_10",
)

ORG_SIZE_MAP: Dict[str, float] = {
    "Just me - I am a freelancer, sole proprietor, etc.": 1.0,
    "Less than 20 employees": 2.0,
    "20 to 99 employees": 3.0,
    "100 to 499 employees": 4.0,
    "500 to 999 employees": 5.0,
    "1,000 to 4,999 employees": 6.0,
    "5,000 to 9,999 employees": 7.0,
    "10,000 or more employees": 8.0,
}

AGE_MAP: Dict[str, float] = {
    "Under 18 years old": 1.0,
    "18-24 years old": 2.0,
    "25-34 years old": 3.0,
    "35-44 years old": 4.0,
    "45-54 years old": 5.0,
    "55-64 years old": 6.0,
    "65 years or older": 7.0,
}

EDUCATION_MAP: Dict[str, float] = {
    "Primary/elementary school": 1.0,
    (
        "Secondary school (e.g. American high school, German Realschule "
        "or Gymnasium, etc.)"
    ): 2.0,
    "Some college/university study without earning a degree": 3.0,
    "Associate degree (A.A., A.S., etc.)": 4.0,
    "Bachelor's degree (B.A., B.S., B.Eng., etc.)": 5.0,
    "Master's degree (M.A., M.S., M.Eng., MBA, etc.)": 6.0,
    "Professional degree (JD, MD, Ph.D, Ed.D, etc.)": 7.0,
}

AI_DAILY_MAP: Dict[str, float] = {
    "<1 hour and not every day": 1.0,
    "<1 hour every day": 2.0,
    "1-2 hours/day": 3.0,
    "2-4 hours/day": 4.0,
    "4+ hours/day": 5.0,
}

AI_SENTIMENT_MAP: Dict[str, float] = {
    "Very unfavorable": 1.0,
    "Somewhat unfavorable": 2.0,
    "Neutral": 3.0,
    "Somewhat favorable": 4.0,
    "Very favorable": 5.0,
}

AI_COMPLEX_MAP: Dict[str, float] = {
    "Very poor at handling complex tasks": 1.0,
    "Bad at handling complex tasks": 2.0,
    "Neither good or bad at handling complex tasks": 3.0,
    "Good, but not great at handling complex tasks": 4.0,
    "Very well at handling complex tasks": 5.0,
}

CONTEXT_FREQ_MAP: Dict[str, float] = {
    "Never": 1.0,
    "Rarely": 2.0,
    "Sometimes": 3.0,
    "Often": 4.0,
    "Very often": 5.0,
}

AI_SAT_ITEM_MAP: Dict[str, float] = {
    "Greatly decreased": -2.0,
    "Somewhat decreased": -1.0,
    "No change": 0.0,
    "Somewhat improved": 1.0,
    "Greatly improved": 2.0,
}

AI_IMPACT_ITEM_MAP: Dict[str, float] = {
    "More impractical than useful, not useful": -1.0,
    "No strong opinion": 0.0,
    "Useful": 1.0,
    "Very useful": 2.0,
}

JOB_EASE_AI_COLS: Tuple[str, ...] = (
    "JobEaseAI_1",
    "JobEaseAI_2",
    "JobEaseAI_3",
    "JobEaseAI_4",
    "JobEaseAI_5",
    "JobEaseAI_6",
    "JobEaseAI_8",
)

JOB_DIFF_AI_COLS: Tuple[str, ...] = (
    "JobDifficultyAI_1",
    "JobDifficultyAI_2",
    "JobDifficultyAI_3",
    "JobDifficultyAI_4",
    "JobDifficultyAI_5",
    "JobDifficultyAI_6",
    "JobDifficultyAI_7",
)

# ContextProblems options that state there is no problem, so they are not counted
NO_CONTEXT_PROBLEM_OPTIONS: Tuple[str, ...] = (
    "I usually have the context I need",
    "Not applicable",
)

AI_SAT_COLS: Tuple[str, ...] = tuple(f"AISat_{i}" for i in range(1, 8))
AI_IMPACT_COLS: Tuple[str, ...] = tuple(f"AIImpact_{i}" for i in range(1, 8))


def build_happiness_dataset(
    df: pd.DataFrame,
    happy_threshold: int = 9,
    unhappy_threshold: int = 6,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Filter non-null JobSat rows, build target columns, and drop leakage.

    Parameters
    ----------
    df : pd.DataFrame
        Raw 2026 survey DataFrame.
    happy_threshold : int, default 9
        Minimum JobSat score (0-10) defining the Happy tier (official 2026: 9-10).
    unhappy_threshold : int, default 6
        Maximum JobSat score defining the Not Happy tier (official 2026: 0-6).

    Returns
    -------
    X_raw : pd.DataFrame
        Feature DataFrame with leakage, ID, and all-null columns removed.
    targets : pd.DataFrame
        DataFrame with `job_sat`, `y_happy`, `y_unhappy`, and `jobsat_tier`.
    """
    job_sat = pd.to_numeric(df["JobSat"], errors="coerce")
    valid_mask = job_sat.notna()

    sub = df.loc[valid_mask].copy().reset_index(drop=True)
    y_num = job_sat.loc[valid_mask].reset_index(drop=True)

    tier = pd.Series("Complacent", index=y_num.index, dtype="object")
    tier = tier.mask(y_num >= happy_threshold, "Happy")
    tier = tier.mask(y_num <= unhappy_threshold, "Not Happy")

    targets = pd.DataFrame(
        {
            "job_sat": y_num,
            "y_happy": (y_num >= happy_threshold).astype(int),
            "y_unhappy": (y_num <= unhappy_threshold).astype(int),
            "jobsat_tier": tier,
        }
    )

    drop_present = [c for c in LEAKAGE_AND_DROP_COLS if c in sub.columns]
    X_raw = sub.drop(columns=drop_present)
    return X_raw, targets


def _row_mean_mapped(
    df: pd.DataFrame,
    cols: Tuple[str, ...],
    mapping: Dict[str, float],
) -> pd.Series:
    """Map Likert matrix columns to numbers and return per-row mean."""
    present_cols = [c for c in cols if c in df.columns]
    if not present_cols:
        return pd.Series(np.nan, index=df.index, dtype=float)
    mapped = pd.DataFrame({c: df[c].map(mapping) for c in present_cols}, index=df.index)
    return mapped.mean(axis=1)


def _any_yes(df: pd.DataFrame, cols: Tuple[str, ...]) -> pd.Series:
    """Return 1 where any of the AI follow-up columns was answered "Yes, ..."."""
    present_cols = [c for c in cols if c in df.columns]
    flags = pd.Series(False, index=df.index)
    for col in present_cols:
        flags |= df[col].astype("string").str.startswith("Yes").fillna(False)
    return flags.astype(int)


def engineer_happiness_features(X_raw: pd.DataFrame) -> pd.DataFrame:
    """Create deterministic row-level engineered, ordinal, and binary-signal features.

    All operations are strictly row-wise (no cross-row statistics) so this
    function can be applied safely before or inside a train/test split without
    data leakage.

    Parameters
    ----------
    X_raw : pd.DataFrame
        Survey feature DataFrame (with leakage columns already removed).

    Returns
    -------
    pd.DataFrame
        Curated feature DataFrame ready for `ColumnTransformer` encoding.
    """
    out = pd.DataFrame(index=X_raw.index)

    # 1. Numeric features (clipped to defensible domain bounds)
    work_exp = pd.to_numeric(X_raw.get("WorkExp"), errors="coerce").clip(0, 55)
    years_code = pd.to_numeric(X_raw.get("YearsCode"), errors="coerce").clip(0, 65)
    tool_count = pd.to_numeric(X_raw.get("ToolCount"), errors="coerce").clip(0, 50)
    ai_tool_count = pd.to_numeric(X_raw.get("AIToolCount"), errors="coerce").clip(0, 30)
    raw_comp = pd.to_numeric(X_raw.get("ConvertedCompYearly"), errors="coerce")
    clipped_comp = raw_comp.where(raw_comp.between(1_000, 500_000))

    out["work_exp"] = work_exp
    out["pre_career_coding_yrs"] = (years_code - work_exp).clip(-5, 30)
    out["tool_count"] = tool_count
    out["ai_tool_count"] = ai_tool_count
    out["log_comp_usd"] = np.log1p(clipped_comp)

    # 2. Explicit ordinal encodings (string -> ordered numeric)
    out["org_size_ord"] = X_raw["OrgSize"].map(ORG_SIZE_MAP)
    out["age_ord"] = X_raw["Age"].map(AGE_MAP)
    out["education_ord"] = X_raw["Education"].map(EDUCATION_MAP)
    out["ai_daily_ord"] = X_raw["AIDaily"].map(AI_DAILY_MAP)
    out["ai_sentiment_ord"] = X_raw["AISentiment"].map(AI_SENTIMENT_MAP)
    out["ai_complex_ord"] = X_raw["AIComplex"].map(AI_COMPLEX_MAP)
    out["context_freq_ord"] = X_raw["ContextFreq"].map(CONTEXT_FREQ_MAP)

    # 3. Matrix summaries (collapsing sparse 40-45% null Likert blocks cleanly)
    out["mean_ai_sat_score"] = _row_mean_mapped(X_raw, AI_SAT_COLS, AI_SAT_ITEM_MAP)
    out["mean_ai_impact_score"] = _row_mean_mapped(
        X_raw, AI_IMPACT_COLS, AI_IMPACT_ITEM_MAP
    )

    # 4. Missingness-as-signal binary flags (preserving informative 30-90% nulls)
    out["reported_compensation"] = raw_comp.notna().astype(int)
    out["uses_ai_daily"] = X_raw["AIDaily"].notna().astype(int)
    out["answered_ai_block"] = X_raw["AISentiment"].notna().astype(int)
    out["has_admired_llm"] = (
        X_raw["LLMAdmired"].notna().astype(int) if "LLMAdmired" in X_raw.columns else 0
    )
    out["has_admired_knowmgmt"] = (
        X_raw["KnowMgmtAdmired"].notna().astype(int)
        if "KnowMgmtAdmired" in X_raw.columns
        else 0
    )
    # "No, AI was not a reason" and "I'm not sure" must not count as AI involvement
    out["ai_helped_ease_job"] = _any_yes(X_raw, JOB_EASE_AI_COLS)
    out["ai_caused_job_difficulty"] = _any_yes(X_raw, JOB_DIFF_AI_COLS)

    # 5. Multi-select breadth counts & key domain binary flags
    langs = X_raw.get("LanguagesHaveWorkedWith", pd.Series(np.nan, index=X_raw.index))
    clouds = X_raw.get("CloudPlatHaveWorkedWith", pd.Series(np.nan, index=X_raw.index))
    dbs = X_raw.get("DatabasesHaveWorkedWith", pd.Series(np.nan, index=X_raw.index))
    agents = X_raw.get(
        "AICodeAgentHaveWorkedWith", pd.Series(np.nan, index=X_raw.index)
    )
    ctx_probs = X_raw.get("ContextProblems", pd.Series(np.nan, index=X_raw.index))

    out["num_languages"] = count_multiselect_items(langs)
    out["num_clouds"] = count_multiselect_items(clouds)
    out["num_databases"] = count_multiselect_items(dbs)
    out["num_ai_agents"] = count_multiselect_items(agents)
    out["num_context_problems"] = count_multiselect_items(
        ctx_probs, exclude=NO_CONTEXT_PROBLEM_OPTIONS
    )
    out["uses_big3_cloud"] = (
        clouds.astype(str)
        .str.contains("Amazon Web Services|Microsoft Azure|Google Cloud", na=False)
        .astype(int)
    )
    out["uses_coding_agent"] = agents.notna().astype(int)

    # 6. Nominal categorical columns (preserved for RareCategoryGrouper + OHE)
    nominal_cols = [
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
    for col in nominal_cols:
        if col in X_raw.columns:
            out[col] = X_raw[col].astype("object")
        else:
            out[col] = pd.Series(np.nan, index=X_raw.index, dtype="object")

    # 7. Multi-select raw columns for train-fitted Top-K binary encoding
    multiselect_cols = [
        "LanguagesHaveWorkedWith",
        "CloudPlatHaveWorkedWith",
        "LLMHaveWorkedWith",
        "AICodeAgentHaveWorkedWith",
    ]
    for col in multiselect_cols:
        if col in X_raw.columns:
            out[col] = X_raw[col].astype("object")
        else:
            out[col] = pd.Series(np.nan, index=X_raw.index, dtype="object")

    return out


class RareCategoryGrouper(BaseEstimator, TransformerMixin):
    """Group infrequent categories into `'Other'` and missing values into `'Missing'`.

    Learns frequent category sets strictly during `.fit()` on training data to
    prevent data leakage.
    """

    def __init__(
        self,
        min_count: int = 50,
        missing_label: str = "Missing",
        other_label: str = "Other",
    ) -> None:
        self.min_count = min_count
        self.missing_label = missing_label
        self.other_label = other_label

    def fit(
        self, X: pd.DataFrame, y: Optional[pd.Series] = None
    ) -> "RareCategoryGrouper":
        """Learn frequent category values per column from training data."""
        X_df = pd.DataFrame(X)
        self.feature_names_in_ = np.asarray(X_df.columns, dtype=object)
        self.frequent_categories_: Dict[object, set] = {}
        for col in X_df.columns:
            filled = X_df[col].fillna(self.missing_label).astype(str)
            counts = filled.value_counts()
            keep = set(counts[counts >= self.min_count].index)
            keep.add(self.missing_label)
            self.frequent_categories_[col] = keep
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Replace missing values and rare/unseen categories."""
        X_df = pd.DataFrame(X).copy()
        for col in X_df.columns:
            keep = self.frequent_categories_.get(col, {self.missing_label})
            filled = X_df[col].fillna(self.missing_label).astype(str)
            X_df[col] = filled.where(filled.isin(keep), self.other_label)
        return X_df

    def get_feature_names_out(
        self, input_features: Optional[List[str]] = None
    ) -> np.ndarray:
        """Return output column names unchanged."""
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        return self.feature_names_in_


class MultiSelectTopKEncoder(BaseEstimator, TransformerMixin):
    """Encode semicolon-delimited multi-select columns as Top-K binary indicators.

    Learns the Top-K most frequent items per column strictly on the training
    split during `.fit()`.
    """

    def __init__(self, top_k: int = 10, delimiter: str = ";") -> None:
        self.top_k = top_k
        self.delimiter = delimiter

    def fit(
        self, X: pd.DataFrame, y: Optional[pd.Series] = None
    ) -> "MultiSelectTopKEncoder":
        """Learn Top-K items per multi-select column from training data."""
        X_df = pd.DataFrame(X)
        self.columns_ = list(X_df.columns)
        self.top_items_: Dict[str, List[str]] = {}
        self.output_names_: List[str] = []

        for col in self.columns_:
            non_null = X_df[col].dropna().astype(str)
            if len(non_null) == 0:
                items: List[str] = []
            else:
                exploded = (
                    non_null.str.split(self.delimiter)
                    .explode()
                    .str.strip()
                    .replace("", pd.NA)
                    .dropna()
                )
                items = exploded.value_counts().head(self.top_k).index.tolist()
            self.top_items_[col] = items
            prefix = col.replace("HaveWorkedWith", "")
            for item in items:
                clean_item = (
                    item.lower()
                    .replace(" ", "_")
                    .replace("/", "_")
                    .replace("(", "")
                    .replace(")", "")
                )
                self.output_names_.append(f"{prefix}__{clean_item}")

        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """Transform multi-select columns into a binary 0/1 numpy array."""
        X_df = pd.DataFrame(X)
        encoded_cols: List[np.ndarray] = []

        for col in self.columns_:
            item_sets = [
                (
                    {p.strip() for p in str(val).split(self.delimiter) if p.strip()}
                    if pd.notna(val)
                    else set()
                )
                for val in X_df[col]
            ]
            for item in self.top_items_[col]:
                encoded_cols.append(
                    np.fromiter(
                        (1.0 if item in s else 0.0 for s in item_sets),
                        dtype=float,
                        count=len(item_sets),
                    )
                )

        if not encoded_cols:
            return np.empty((len(X_df), 0), dtype=float)
        return np.column_stack(encoded_cols)

    def get_feature_names_out(
        self, input_features: Optional[List[str]] = None
    ) -> np.ndarray:
        """Return generated binary feature names."""
        return np.asarray(self.output_names_, dtype=object)
