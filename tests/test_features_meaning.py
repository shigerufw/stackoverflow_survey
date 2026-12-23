"""Engineered features must keep the meaning of the survey answers."""

import pandas as pd

from stackoverflow_survey.data import count_multiselect_items
from stackoverflow_survey.features import NO_CONTEXT_PROBLEM_OPTIONS, _any_yes


def test_ai_flag_requires_a_yes_answer() -> None:
    df = pd.DataFrame(
        {
            "JobEaseAI_1": [
                "Yes, AI or AI agents were the main reason",
                "No, AI or AI agents were not a reason",
                "I\u2019m not sure",
                None,
            ]
        }
    )
    assert _any_yes(df, ("JobEaseAI_1",)).tolist() == [1, 0, 0, 0]


def test_no_problem_answers_are_not_counted() -> None:
    answers = pd.Series(
        [
            "I usually have the context I need",
            "Not applicable",
            "Information is outdated;Information is incomplete",
            None,
        ]
    )
    counts = count_multiselect_items(answers, exclude=NO_CONTEXT_PROBLEM_OPTIONS)
    assert counts.iloc[:3].tolist() == [0.0, 0.0, 2.0]
    assert pd.isna(counts.iloc[3])
