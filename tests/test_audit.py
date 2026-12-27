"""Tests for the convergence-audit helpers."""

import numpy as np
import pandas as pd

from stackoverflow_survey.audit import encode_column


def test_encode_column_keeps_unanswered_as_nan() -> None:
    series = pd.Series(["a;b", "b", None], name="Q")
    out = encode_column(series, min_count=1)
    assert out["Q=a"].iloc[:2].tolist() == [1.0, 0.0]
    assert out["Q=b"].iloc[:2].tolist() == [1.0, 1.0]
    assert out.iloc[2].isna().all()


def test_encode_column_passes_numbers_through() -> None:
    out = encode_column(pd.Series([1, 2, np.nan], name="n"))
    assert out.columns.tolist() == ["n"]
    assert out["n"].iloc[:2].tolist() == [1.0, 2.0]
