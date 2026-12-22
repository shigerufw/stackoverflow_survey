# stackoverflow_survey
Analysis of the Stack Overflow Developer Survey with the CRISP-DM process (Udacity data-science project).

## CRISP-DM mapping
| Phase | Docs | Notebook |
|---|---|---|
| 1 Business understanding | `docs/crisp-dm/01-*` | `notebooks/01_*` |
| 2 Data understanding | `docs/crisp-dm/02-*` | `notebooks/02_*` |
| 3 Data preparation | `docs/crisp-dm/03-*` | `notebooks/03_*` |
| 4 Modeling | `docs/crisp-dm/04-*` | `notebooks/04_*` |
| 5 Evaluation | `docs/crisp-dm/05-*` | `notebooks/05_*` |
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
