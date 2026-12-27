"""Unit tests for stackoverflow_survey.data utilities."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from stackoverflow_survey.data import (
    count_multiselect_items,
    load_survey_data,
    load_survey_schema,
    split_multiselect_counts,
    summarize_missingness,
)


def test_load_survey_data_handles_bom_and_na(tmp_path: Path) -> None:
    """Verify UTF-8 BOM stripping and literal NA parsing."""
    csv_content = (
        "\ufeffResponseId,Country,ConvertedCompYearly\n"
        "1,United States of America,150000\n"
        "2,Brazil,NA\n"
    )
    (tmp_path / "survey_results_public.csv").write_text(csv_content, encoding="utf-8")

    df = load_survey_data(data_dir=tmp_path)
    assert list(df.columns) == ["ResponseId", "Country", "ConvertedCompYearly"]
    assert len(df) == 2
    assert pd.isna(df.loc[1, "ConvertedCompYearly"])
    assert df.loc[0, "ConvertedCompYearly"] == 150000


def test_load_survey_schema_missing_raises(tmp_path: Path) -> None:
    """Verify missing schema raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        load_survey_schema(data_dir=tmp_path)


def test_summarize_missingness() -> None:
    """Verify missingness counts, percentages, and schema join."""
    df = pd.DataFrame(
        {
            "a": [1, 2, np.nan, np.nan],
            "b": [np.nan, np.nan, np.nan, np.nan],
            "c": ["x", "y", "z", "w"],
        }
    )
    schema = pd.DataFrame(
        {
            "column": ["a", "b", "c"],
            "type": ["TE", "Matrix", "MC"],
            "transformation": ["Original", "Original", "Original"],
        }
    )
    summary = summarize_missingness(df, schema=schema)
    assert summary.loc[0, "column"] == "b"
    assert summary.loc[0, "missing_pct"] == 100.0
    assert summary.loc[1, "column"] == "a"
    assert summary.loc[1, "missing_pct"] == 50.0
    assert summary.loc[2, "column"] == "c"
    assert summary.loc[2, "missing_pct"] == 0.0


def test_split_multiselect_counts() -> None:
    """Verify semicolon-delimited frequency counting out of non-null rows."""
    series = pd.Series(["Python;SQL", "Python;JavaScript", np.nan, "SQL"])
    counts = split_multiselect_counts(series)
    python_row = counts[counts["item"] == "Python"].iloc[0]
    sql_row = counts[counts["item"] == "SQL"].iloc[0]
    js_row = counts[counts["item"] == "JavaScript"].iloc[0]

    assert python_row["count"] == 2
    assert python_row["pct_of_respondents"] == pytest.approx(66.67, abs=0.01)
    assert sql_row["count"] == 2
    assert js_row["count"] == 1


def test_count_multiselect_items() -> None:
    """Verify per-row item counting preserves NaN for missing responses."""
    series = pd.Series(["Python;SQL;Bash", "Rust", np.nan])
    counts = count_multiselect_items(series)
    assert counts.iloc[0] == 3.0
    assert counts.iloc[1] == 1.0
    assert pd.isna(counts.iloc[2])
