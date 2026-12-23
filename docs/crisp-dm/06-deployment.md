# Phase 6: Deployment — Model Persistence & FastAPI Serving (CRISP-DM)

> **Notebooks:**
> 1. [`notebooks/06_model_saving_and_loading.ipynb`](../../notebooks/06_model_saving_and_loading.ipynb) (`10` cells, `0` errors) — Refit, save, git-ignore check, and step-by-step Load & Predict guide
> 2. [`notebooks/07_api_serving.ipynb`](../../notebooks/07_api_serving.ipynb) (`8` cells, `0` errors) — Live in-notebook FastAPI server (`uvicorn` + `httpx`)
>
> **Reusable Modules:** [`src/stackoverflow_survey/serving.py`](../../src/stackoverflow_survey/serving.py), [`src/stackoverflow_survey/api.py`](../../src/stackoverflow_survey/api.py)  
> **Unit Tests:** [`tests/test_serving.py`](../../tests/test_serving.py), [`tests/test_api.py`](../../tests/test_api.py) (`32/32` total `pytest` tests passing)  
> **Saved Deployment Artifact (git-ignored):** `models/happiness_model_deploy.joblib` (`561.9 KB`, matched by `models/*.joblib` in `.gitignore`)

---

## 1. Step-by-Step Guide: Saving & Loading the Best Model

### Why the Model Binary Is Git-Ignored
Serialized `scikit-learn` / `lightgbm` artifacts (`models/*.joblib`, `models/*.pkl`) are kept out of Git via `.gitignore` (while `models/.gitkeep` preserves the directory). Anyone cloning the repo can regenerate the exact `LightGBM (leaves=15, min_child=40)` bundle deterministically in ~2 seconds.

### A. Saving / Exporting the Deployment Bundle
1. **Via Notebook:** Run [`notebooks/06_model_saving_and_loading.ipynb`](../../notebooks/06_model_saving_and_loading.ipynb) top-to-bottom.
2. **Via CLI (Fresh Clone Regeneration):**
   ```bash
   PYTHONPATH=src uv run python -m stackoverflow_survey.serving
   ```
3. **What Gets Saved (`models/happiness_model_deploy.joblib`, `561.9 KB`):**
   - `pipeline`: Fitted `ColumnTransformer` + `LGBMClassifier` trained on `X_train + X_val` (`15,100` rows; `X_test` untouched)
   - `threshold`: `0.49` (validation-selected operating point)
   - `baseline_persona` & `baseline_score` (`0.1913`): Median/mode reference developer so callers only send fields they want to customize
   - `feature_columns` (46 columns), `categorical_options` (valid category strings for API discovery), `created_at_utc`, `sklearn_version` (`1.10.0`), `lightgbm_version` (`4.7.0`)
4. **Verify Git Ignore:**
   ```bash
   git check-ignore -v models/happiness_model_deploy.joblib
   # .gitignore:26:models/*.joblib    models/happiness_model_deploy.joblib
   ```

### B. Loading & Predicting in Python
```python
from stackoverflow_survey.serving import load_deployment_artifact, predict_from_payload

# 1. Load once at startup (validates all 10 required keys & checks library versions)
artifact = load_deployment_artifact()

# 2. Score a partial developer profile (omitted fields inherit baseline_persona)
result = predict_from_payload(
    artifact,
    {
        "JobEase": "Supportive teammates, managers, or mentors",
        "JobDifficulty": "Nothing has made my job harder in the past 6 months",
    },
)
print(result)
# {'happy_score': 0.7368, 'predicted_happy': True, 'predicted_label': 'Happy',
#  'threshold': 0.49, 'baseline_score': 0.1913, 'delta_vs_baseline_pp': 54.55, ...}
```

---

## 2. FastAPI Serving Runbook (`src/stackoverflow_survey/api.py`)

### Endpoints
| Method & Path | Purpose |
|---|---|
| `GET /health` | Liveness check + loaded model name, threshold (`0.49`), `baseline_score`, timestamp |
| `GET /schema` | Discoverable example payload, top valid category options (no `"Missing"`), and numeric bounds |
| `POST /predict` | Accepts optional developer profile JSON (`extra="forbid"` -> HTTP `422` on typos); maps `annual_comp_usd` to `log_comp_usd` + `reported_compensation=1` |

### Verified Live HTTP Results (Inside `notebooks/07_api_serving.ipynb`)

| Persona | HTTP Status | `happy_score` | `Δ vs. Baseline` | Predicted Label | Latency (ms) |
|---|---:|---:|---:|---|---:|
| 1. Baseline Persona (`{}`) | 200 | 0.1913 | 0.00 pp | Not Happy | ~10 ms |
| 2. Pure `$250k` Raise (`{"annual_comp_usd": 250000}`) | 200 | 0.2201 | +2.87 pp | Not Happy | ~10 ms |
| 3. Supportive Team + No Friction | 200 | 0.7368 | +54.55 pp | Happy | ~9 ms |
| 4. "Thriving 2026 Workplace" | 200 | 0.8142 | +62.29 pp | Happy | ~11 ms |

### Running Standalone in a Terminal
```bash
# Start local FastAPI server (Swagger UI available at http://127.0.0.1:8000/docs)
PYTHONPATH=src uv run uvicorn stackoverflow_survey.api:create_app --factory --host 127.0.0.1 --port 8000

# Health check
curl -s http://127.0.0.1:8000/health | python -m json.tool

# Predict
curl -s -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"JobEase": "Supportive teammates, managers, or mentors", "TechBudget": "Increased", "annual_comp_usd": 150000}' \
  | python -m json.tool
```

---

## 3. Next Step (Part B — Communication & Display)
With saving, loading, and FastAPI serving verified end-to-end, the final step is designing how to display and communicate all findings across the project (non-technical Data Science Blog Post, hero/story visuals, complete `README.md`, and the release PR from `develop` → `main`).
