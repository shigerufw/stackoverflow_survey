"""Data loading, schema inspection, and EDA helper utilities."""

from pathlib import Path
from typing import Iterable, Optional

import pandas as pd

from stackoverflow_survey.config import DATA_RAW_2026

PUBLIC_CSV_NAME = "survey_results_public.csv"
SCHEMA_CSV_NAME = "survey_results_schema.csv"


def load_survey_data(
    data_dir: Optional[Path] = None,
    usecols: Optional[Iterable[str]] = None,
) -> pd.DataFrame:
    """Load the 2026 Stack Overflow Developer Survey public CSV.

    Handles the upstream UTF-8 BOM (`utf-8-sig`) and literal `"NA"`
    missing-value markers without mutating files in `data/raw/`.

    Parameters
    ----------
    data_dir : Path, optional
        Directory containing `survey_results_public.csv`. Defaults to
        `DATA_RAW_2026`.
    usecols : Iterable[str], optional
        Subset of column names to load.

    Returns
    -------
    pd.DataFrame
        Raw survey responses DataFrame.
    """
    base_dir = Path(data_dir) if data_dir is not None else DATA_RAW_2026
    csv_path = base_dir / PUBLIC_CSV_NAME
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Survey CSV not found at {csv_path}. "
            "Download the 2026 archive into data/raw/2026/ first."
        )

    return pd.read_csv(
        csv_path,
        encoding="utf-8-sig",
        na_values=["NA"],
        usecols=usecols,
        low_memory=False,
    )


def load_survey_schema(data_dir: Optional[Path] = None) -> pd.DataFrame:
    """Load the 2026 Stack Overflow Developer Survey schema CSV.

    Parameters
    ----------
    data_dir : Path, optional
        Directory containing `survey_results_schema.csv`. Defaults to
        `DATA_RAW_2026`.

    Returns
    -------
    pd.DataFrame
        Schema metadata DataFrame (212 rows).
    """
    base_dir = Path(data_dir) if data_dir is not None else DATA_RAW_2026
    schema_path = base_dir / SCHEMA_CSV_NAME
    if not schema_path.exists():
        raise FileNotFoundError(
            f"Schema CSV not found at {schema_path}. "
            "Download the 2026 archive into data/raw/2026/ first."
        )

    return pd.read_csv(schema_path, encoding="utf-8-sig")


def summarize_missingness(
    df: pd.DataFrame,
    schema: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Compute per-column non-missing counts and missingness rates.

    Parameters
    ----------
    df : pd.DataFrame
        Survey responses DataFrame.
    schema : pd.DataFrame, optional
        Optional schema DataFrame to attach question type and transformation.

    Returns
    -------
    pd.DataFrame
        Summary table sorted by missingness percentage descending.
    """
    n_rows = len(df)
    summary = pd.DataFrame(
        {
            "column": df.columns,
            "dtype": [str(df[col].dtype) for col in df.columns],
            "non_missing": [int(df[col].notna().sum()) for col in df.columns],
            "missing": [int(df[col].isna().sum()) for col in df.columns],
        }
    )
    summary["missing_pct"] = (
        (summary["missing"] / n_rows * 100.0).round(2) if n_rows > 0 else 0.0
    )

    if schema is not None and "column" in schema.columns:
        meta_cols = [
            c
            for c in ["column", "type", "transformation", "question"]
            if c in schema.columns
        ]
        summary = summary.merge(schema[meta_cols], on="column", how="left")

    return summary.sort_values(
        by=["missing_pct", "column"], ascending=[False, True]
    ).reset_index(drop=True)


def split_multiselect_counts(
    series: pd.Series,
    delimiter: str = ";",
) -> pd.DataFrame:
    """Count item frequencies in a semicolon-delimited multi-select column.

    Percentages are computed out of non-missing respondents for the question,
    matching Stack Overflow's official reporting convention.

    Parameters
    ----------
    series : pd.Series
        Multi-select survey column.
    delimiter : str, default ";"
        Delimiter separating selected options.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns `item`, `count`, and `pct_of_respondents`.
    """
    non_null = series.dropna().astype(str)
    n_respondents = len(non_null)
    if n_respondents == 0:
        return pd.DataFrame(columns=["item", "count", "pct_of_respondents"])

    items = (
        non_null.str.split(delimiter).explode().str.strip().replace("", pd.NA).dropna()
    )
    counts = items.value_counts()
    result = pd.DataFrame(
        {
            "item": counts.index,
            "count": counts.values,
            "pct_of_respondents": (counts.values / n_respondents * 100.0).round(2),
        }
    )
    return result.reset_index(drop=True)


def count_multiselect_items(
    series: pd.Series,
    delimiter: str = ";",
    exclude: Iterable[str] = (),
) -> pd.Series:
    """Count how many items each respondent selected in a multi-select column.

    Missing values remain NaN so callers can distinguish non-response from 0.

    Parameters
    ----------
    series : pd.Series
        Multi-select survey column.
    delimiter : str, default ";"
        Delimiter separating selected options.
    exclude : Iterable[str], default ()
        Options left out of the count (e.g. "Not applicable").

    Returns
    -------
    pd.Series
        Float Series with item counts per respondent.
    """

    skipped = set(exclude)

    def _count(val: object) -> float:
        if pd.isna(val):
            return float("nan")
        parts = [p.strip() for p in str(val).split(delimiter) if p.strip()]
        return float(len([p for p in parts if p not in skipped]))

    return series.map(_count)
