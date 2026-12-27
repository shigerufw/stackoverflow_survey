# Stack Overflow 2026 Developer Survey — Developer Happiness Analysis & Predictor

> **Published Medium Post:** [*"Hi, How Happy Are You?"* on Medium](https://medium.com/@shigerufw/hi-how-happy-are-you-94c91f133abe?sharedUserId=shigerufw) · [Markdown (`docs/crisp-dm/07-medium-post.md`)](docs/crisp-dm/07-medium-post.md) · [HTML Preview (`reports/medium_post_mock.html`)](reports/medium_post_mock.html)

An end-to-end data science project applying the **CRISP-DM** methodology to the **2026 Stack Overflow Developer Survey** (`n = 30,903` respondents across `169` countries, `212` columns, `467` technologies). While the official 2026 report focuses heavily on mainstream AI adoption (`73%` daily usage) and solo developers doubling (`4% -> 10.5%`), this study investigates the quieter human question underneath: **why are only `22.2%` of developers happy at work (`JobSat >= 9`), and what actually moves the needle?**

---

## Key Findings & Model Summary (Q1–Q4)

| Business Question | Headline Finding |
|---|---|
| **Q1 — Top Happiness Drivers** | Held-out Permutation Importance (`X_test`, `n = 3,776`) proves everyday work friction — **`JobEase` (`+0.0479` ROC-AUC drop)**, **`JobDifficulty` (`+0.0345`)**, and **`TechBudget` (`+0.0197`)** — outweighs compensation (`+0.0047`), AI sentiment (`+0.0037`), and tech stack. Supportive teammates (`OR = 1.67`) and growing budgets (`OR = 1.47`) lift happiness odds; leadership churn (`OR = 0.62`) and budget cuts (`OR = 0.68`) drag them down. |
| **Q2 — Unusual 2026 Insights** | **Autonomy vs. Paycheck:** Solo developers earn ~45% less at the median (`$60k` vs. `$109.6k` at 10,000+ orgs) yet are **2× more likely to be Happy** (`35.2%` vs. `17.5%`). **Seniority–AI Paradox:** Veterans (`16+ yrs`) are far more favorable toward AI than early-career devs (`69.5%` vs. `53.3%`). **Hybrid Dip:** Hybrid workers trail both Remote (`23.6%`) and In-Person (`22.1%`) at `17.8%–18.7%` Happy. |
| **Q3 — Held-Out Model Accuracy** | Locked **`LightGBM (leaves=15, min_child=40)`** (`threshold = 0.49`) achieves **`0.7179` ROC-AUC** (matching 5-fold CV `0.7174 ± 0.0177`), **`0.4271` PR-AUC** (`~2×` the `0.2225` Dummy baseline), and **`64.8%` Recall** (`544 / 840` Happy developers caught) on the untouched test set, confirmed by a **`LogReg (alpha=30)`** companion (`0.7102` ROC-AUC) and a convergence audit showing raw unengineered features add `< 0.01` AUC. |
| **Q4 — 2026 Happiness Simulator** | Starting from the median/mode baseline developer (`19.1%` score), a pure **`$250k` raise alone** adds only **`+2.9 pp`** (`22.0%`), whereas **Supportive Team + No Major Job Friction** adds **`+54.6 pp`** (`73.7%`, flipping to **Happy**) — nearly **19×** the pay-only lift. A combined *"Thriving 2026 Workplace"* reaches **`81.4%` (`+62.3 pp`)**. *(Observational survey associations, not causal guarantees.)* |

---

## CRISP-DM Workflow & Notebook Map

Every CRISP-DM phase has a dedicated documentation file in `docs/crisp-dm/` backed by reproducible, top-to-bottom executable notebooks in `notebooks/` and tested Python modules in `src/stackoverflow_survey/`.

| CRISP-DM Phase | Documentation | Notebook(s) | Core Focus |
|---|---|---|---|
| **1. Business Understanding** | [`01-business-understanding.md`](docs/crisp-dm/01-business-understanding.md) | — | Project goals, Q1–Q4 definitions, 2026 dataset audit, success criteria |
| **2. Data Understanding** | [`02-data-understanding.md`](docs/crisp-dm/02-data-understanding.md) | [`01_data_understanding.ipynb`](notebooks/01_data_understanding.ipynb) | Survey funnel, official benchmark parity, Q2 paradoxes, 10 EDA charts |
| **3. Data Preparation** | [`03-data-preparation.md`](docs/crisp-dm/03-data-preparation.md) | [`02_data_preparation.ipynb`](notebooks/02_data_preparation.ipynb) | Leakage removal (`JobSatComplacent`, skip-logic audit), 60/20/20 split, leak-free `ColumnTransformer` |
| **4. Modeling & Audit** | [`04-modeling.md`](docs/crisp-dm/04-modeling.md) | [`03_converging_analysis.ipynb`](notebooks/03_converging_analysis.ipynb), [`04_modeling.ipynb`](notebooks/04_modeling.ipynb) | 6-model timed benchmark, tuning, validation thresholding, structural ablation & convergence audit |
| **5. Evaluation** | [`05-evaluation.md`](docs/crisp-dm/05-evaluation.md) | [`05_evaluation.ipynb`](notebooks/05_evaluation.ipynb) | Held-out `X_test` metrics & calibration (Q3), subgroup audit, Permutation Importance/Odds/PDPs (Q1), Simulator (Q4) |
| **6. Deployment & Communication** | [`06-deployment.md`](docs/crisp-dm/06-deployment.md), [`07-medium-post.md`](docs/crisp-dm/07-medium-post.md) | [`06_model_saving_and_loading.ipynb`](notebooks/06_model_saving_and_loading.ipynb), [`07_api_serving.ipynb`](notebooks/07_api_serving.ipynb) | Self-contained `joblib` persistence, live FastAPI serving (`~10 ms` latency), [published Medium post](https://medium.com/@shigerufw/hi-how-happy-are-you-94c91f133abe?sharedUserId=shigerufw) & HTML mock |

---

## Repository Folder Structure

```text
stackoverflow_survey/
├── data/                              # Git-ignored (only .gitkeep tracked); never edit raw files
│   ├── raw/2026/                      # Place survey_results_public.csv & survey_results_schema.csv here
│   ├── interim/                       # Intermediate scratch data (optional)
│   ├── processed/                     # Processed datasets (optional)
│   └── external/                      # External reference files (optional)
├── docs/
│   └── crisp-dm/                      # One markdown report per CRISP-DM phase (01–06) + Medium post (07)
├── models/                            # Git-ignored model binaries (*.joblib, *.pkl); regenerated via CLI
│   └── .gitkeep
├── notebooks/                         # Sequential Jupyter notebooks (01–07) following CRISP-DM
│   ├── 01_data_understanding.ipynb
│   ├── 02_data_preparation.ipynb
│   ├── 03_converging_analysis.ipynb
│   ├── 04_modeling.ipynb
│   ├── 05_evaluation.ipynb
│   ├── 06_model_saving_and_loading.ipynb
│   ├── 07_api_serving.ipynb
│   └── README.md
├── reports/
│   ├── figures/                       # 28 exported PNG charts (eda_*, prep_*, conv_*, model_*, eval_*)
│   └── medium_post_mock.html          # Standalone Medium-styled browser preview of the blog post
├── src/
│   └── stackoverflow_survey/          # Reusable, PEP8-compliant Python package imported by notebooks
│       ├── config.py                  # Canonical project paths
│       ├── data.py                    # UTF-8-BOM CSV loader, schema loader, missingness & multi-select helpers
│       ├── features.py                # Target creation, leakage exclusion, ordinal mappings, custom transformers
│       ├── preprocessing.py           # Leak-free ColumnTransformer & stratified 60/20/20 splitter
│       ├── audit.py                   # Convergence & raw-vs-engineered audit helpers
│       ├── modeling.py                # 6-model benchmark, timed CV, threshold sweep, ablation, joblib helpers
│       ├── evaluation.py              # Held-out metrics, calibration, subgroups, permutation importance, PDPs, simulator
│       ├── serving.py                 # Deployment artifact export/load, version checks, payload scoring & CLI
│       └── api.py                     # FastAPI app factory (/health, /schema, /predict) with Pydantic validation
├── tests/                             # 32 pytest unit tests covering every module in src/
│   ├── test_data.py
│   ├── test_features_meaning.py
│   ├── test_preprocessing.py
│   ├── test_audit.py
│   ├── test_modeling.py
│   ├── test_evaluation.py
│   ├── test_serving.py
│   └── test_api.py
├── pytest.ini                         # Pytest configuration (adds src/ to pythonpath)
├── requirements.txt                   # Core Python dependencies
└── README.md
```

**Why `data/raw/` and `models/*.joblib` are git-ignored:**
- The raw 2026 survey CSV is ~117 MB and hosted publicly by Stack Exchange. Keeping it out of Git keeps the repository fast and clean.
- Serialized `scikit-learn`/`lightgbm` binaries (`models/*.joblib`) are version-coupled and bloat Git history; instead, `src/stackoverflow_survey/serving.py` regenerates the exact deployment bundle deterministically in ~2 seconds.

---

## Libraries & Tech Stack

- **Data & Statistics:** `numpy`, `pandas`, `scipy`, `statsmodels`
- **Machine Learning:** `scikit-learn>=1.10`, `lightgbm`, `xgboost`
- **Visualization & Notebooks:** `matplotlib`, `seaborn`, `plotly`, `jupyterlab`, `ipykernel`
- **API & Serving:** `fastapi`, `uvicorn`, `httpx`
- **Testing & Code Quality:** `pytest`, `black`, `flake8`, `uv`

---

## Quickstart

### 1. Create Environment & Install Dependencies
```bash
uv venv && source .venv/bin/activate
uv pip install -r requirements.txt
```

### 2. Download the 2026 Survey Dataset
Download `survey_results_public.csv` and `survey_results_schema.csv` into `data/raw/2026/` from the official Stack Exchange GitHub archive (note: use the `github.com/.../raw/refs/heads/main/...` URL so Git LFS resolves the full CSV rather than a pointer file):
```bash
mkdir -p data/raw/2026
curl -fSL "https://github.com/StackExchange/Survey/raw/refs/heads/main/packages/archive/2026/survey_results_public.csv" \
  -o data/raw/2026/survey_results_public.csv
curl -fSL "https://github.com/StackExchange/Survey/raw/refs/heads/main/packages/archive/2026/survey_results_schema.csv" \
  -o data/raw/2026/survey_results_schema.csv
```

### 3. Run Unit Tests & Linters
```bash
uv run pytest -v
uv run black --check src/ tests/
uv run flake8 --max-line-length=88 src/ tests/
```

### 4. Export the Deployment Model & Start the FastAPI Server
```bash
# Regenerate models/happiness_model_deploy.joblib (~2 seconds)
PYTHONPATH=src uv run python -m stackoverflow_survey.serving

# Launch the FastAPI server (Swagger UI at http://127.0.0.1:8000/docs)
PYTHONPATH=src uv run uvicorn stackoverflow_survey.api:create_app --factory --host 127.0.0.1 --port 8000
```

Test a live prediction in another terminal:
```bash
curl -s -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"JobEase": "Supportive teammates, managers, or mentors", "TechBudget": "Increased", "annual_comp_usd": 150000}' \
  | python -m json.tool
```

### 5. Preview the Medium Blog Post Locally
```bash
open reports/medium_post_mock.html
```

---

## Acknowledgments & Data License

- **Official Results Portal:** [Stack Overflow 2026 Developer Survey](https://survey.stackoverflow.co/2026)
- **Public Dataset Archive:** [StackExchange/Survey (2026 Archive)](https://github.com/StackExchange/Survey/tree/main/packages/archive/2026) — *Stack Overflow Developer Survey*, Stack Exchange Inc., licensed under the [Open Database License (ODbL 1.0)](https://opendatacommons.org/licenses/odbl/1-0/) with database contents under the [Database Contents License (DbCL 1.0)](https://opendatacommons.org/licenses/dbcl/1-0/).
