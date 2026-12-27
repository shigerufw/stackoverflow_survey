# stackoverflow_survey
Analysis of the Stack Overflow Developer Survey with the CRISP-DM process (Udacity data-science project).

## CRISP-DM mapping
| Phase | Docs | Notebook |
|---|---|---|
| 1 Business understanding | `docs/crisp-dm/01-*` | — |
| 2 Data understanding | `docs/crisp-dm/02-*` | `notebooks/01_data_understanding.ipynb` |
| 3 Data preparation | `docs/crisp-dm/03-*` | `notebooks/02_data_preparation.ipynb` |
| 4 Modeling & convergence audit | `docs/crisp-dm/04-*` | `notebooks/03_converging_analysis.ipynb`, `notebooks/04_modeling.ipynb` |
| 5 Evaluation | `docs/crisp-dm/05-*` | `notebooks/05_evaluation.ipynb` |
| 6 Deployment / communication | `docs/crisp-dm/06-*` | blog post / report |

## Structure
```
data/{raw,interim,processed,external}/   # git-ignored
docs/crisp-dm/  notebooks/  reports/figures/
src/stackoverflow_survey/  tests/  models/
```

## Setup
```
uv venv && source .venv/bin/activate
uv pip install -r requirements.txt
```
Download the survey CSV + schema from https://survey.stackoverflow.co/ into `data/raw/`.
