# Phase 4: Modeling (CRISP-DM)

> **Notebook:** [`notebooks/04_modeling.ipynb`](../../notebooks/04_modeling.ipynb) (`19` cells, `0` errors)  
> **Reusable Module:** [`src/stackoverflow_survey/modeling.py`](../../src/stackoverflow_survey/modeling.py) ([`tests/test_modeling.py`](../../tests/test_modeling.py) — `18/18` total `pytest` tests passing)  
> **Persisted Artifact (git-ignored):** `models/happiness_model.joblib`  
> **Split Discipline (`60/20/20`):** Models are fit on **`X_train`/`y_train`** (`n = 11,325`, `60%`), compared/tuned/thresholded on **`X_val`/`y_val`** (`n = 3,775`, `20%`) + 5-fold CV on `X_train`, and **`X_test`/`y_test`** (`n = 3,776`, `20%`) remains **100% untouched** for Phase 5 Evaluation.

---

## 1. 6-Model Timed Benchmark (`X_train`/`y_train` → `X_val`/`y_val` + 5-Fold CV)

> **Technique Note — Leak-Free Train/Val Pipeline + 5-Fold CV Stability Check:** Each estimator is wrapped inside `Pipeline(preprocessor -> model)` so all imputers, scalers, rare-category cutoffs, and Top-K multi-select encoders are fit strictly on `X_train`. Class imbalance (`22.25%` Happy) is handled via `class_weight="balanced"` (`scale_pos_weight=3.50` for XGBoost), and exact wall-clock training times (`fit_time_sec`, `cv_total_time_sec`) are logged for every model.

![6-Model Benchmark on y_happy (Validation vs. 5-Fold CV and Training Time)](../../reports/figures/model_01_cv_comparison_and_time.png)

| Model | Val ROC-AUC (`X_val`) | CV ROC-AUC (`X_train`, 5-fold) | Val PR-AUC | Val Acc | Val Prec | Val Recall | Val F1 | Fit Time (`X_train`) | 5-Fold CV Time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **LogisticRegression** | 0.7216 | 0.7068 ± 0.0185 | 0.4125 | 0.6596 | 0.3569 | 0.6607 | 0.4635 | 0.193s | 1.00s |
| **XGBoost** | 0.7163 | 0.7110 ± 0.0131 | 0.4087 | 0.6901 | 0.3767 | 0.6000 | 0.4628 | 0.384s | 1.98s |
| **HistGradientBoosting** | 0.7161 | 0.7066 ± 0.0182 | 0.4085 | 0.6787 | 0.3655 | 0.6036 | 0.4553 | 0.836s | 5.11s |
| **LightGBM** | 0.7156 | 0.7087 ± 0.0207 | 0.4104 | 0.6911 | 0.3733 | 0.5714 | 0.4516 | 1.177s | 6.01s |
| **RandomForest** | 0.7155 | 0.7081 ± 0.0199 | 0.4097 | 0.7475 | 0.4261 | 0.3881 | 0.4062 | 0.494s | 2.73s |
| **Dummy (Majority)** | 0.5000 | 0.5000 ± 0.0000 | 0.2225 | 0.7775 | 0.0000 | 0.0000 | 0.0000 | 0.152s | 0.73s |

- **Key Takeaway:** `Dummy (Majority)` shows why raw accuracy (`77.75%`) misleads on a `22.25%` class (`0.00` Recall, `0.500` ROC-AUC). All 5 real models land within `0.007` of each other (`0.7155–0.7216`) and nearly double PR-AUC (`0.2225 -> ~0.41`).

---

## 2. Timed Hyperparameter Tuning & Validation Threshold Selection (`X_val` / `y_val`)

> **Technique Note — Regularization/Depth Tuning & Validation Precision–Recall Sweep:** Constraining tree complexity (`max_depth=3–4, reg_lambda=5–10` for XGBoost; `num_leaves=15, min_child_samples=40` for LightGBM; L2 `alpha=10–30` for LogisticRegression) prevents overfitting noisy survey features. Decision thresholds (`0.15–0.85`) are then swept strictly on `X_val`/`y_val` probabilities to pick the optimal F1 operating point without touching `X_test`.

| Tuned Model | Val ROC-AUC | CV ROC-AUC | Val PR-AUC | Val Acc | Val Prec | Val Recall | Val F1 | Fit Time (`X_train`) | 5-Fold CV Time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **LightGBM (leaves=15, min_child=40)** | 0.7267 | 0.7174 ± 0.0177 | 0.4152 | 0.6856 | 0.3781 | 0.6405 | 0.4755 | 0.966s | 4.78s |
| **LogReg (alpha=30)** | 0.7251 | 0.7114 ± 0.0183 | 0.4191 | 0.6654 | 0.3628 | 0.6655 | 0.4696 | 0.204s | 0.83s |
| **LogReg (alpha=10)** | 0.7242 | 0.7098 ± 0.0183 | 0.4167 | 0.6628 | 0.3599 | 0.6619 | 0.4662 | 0.173s | 0.90s |
| **XGBoost (d=3, lr=0.04, reg=5)** | 0.7235 | 0.7167 ± 0.0153 | 0.4177 | 0.6718 | 0.3649 | 0.6417 | 0.4653 | 0.371s | 1.82s |
| **XGBoost (d=4, lr=0.03, reg=10)** | 0.7234 | 0.7167 ± 0.0161 | 0.4157 | 0.6774 | 0.3697 | 0.6381 | 0.4681 | 0.491s | 2.35s |

![Validation Threshold Trade-Off and Precision-Recall Curve](../../reports/figures/model_02_threshold_and_pr_curve.png)

- **Winning Model Selected:** **`LightGBM (leaves=15, min_child=40)`** (Validation ROC-AUC `0.7267`, CV `0.7174`, threshold **`0.49`**).
- **This is a tie:** all tuned candidates span `0.7234–0.7267`, far below the `~0.017` CV standard deviation. `LogReg (alpha=30)` (`0.7251`) is an equally good, more interpretable companion for Phase 5.

---

## 3. Scientific Guardrail Checks on `X_val` / `y_val`

![Guardrail Checks on X_val: Full vs. Structural-Only Ablation vs. Unhappiness Target](../../reports/figures/model_03_ablation_and_targets.png)

- **Structural-Only Ablation** (excluding `JobEase`, `JobDifficulty`, `ai_helped_ease_job`, `ai_caused_job_difficulty`): Validation ROC-AUC is **`0.6789`** (`XGBoost`), **`0.6738`** (`LogisticRegression`) and **`0.6712`** (`LightGBM`), keeping **about 80% of lift above random**.
- **Companion Target (`y_unhappy = JobSat <= 6`, `32.64%`):** `LogisticRegression` `0.7297` ROC-AUC / `0.5696` PR-AUC / `0.5639` F1, `XGBoost` `0.7253`, `LightGBM` `0.7245`.

---

## 4. Why the Models Converge (Preprocessing Audit)

> **Notebook:** [`notebooks/03_converging_analysis.ipynb`](../../notebooks/03_converging_analysis.ipynb) · **Helpers:** [`src/stackoverflow_survey/audit.py`](../../src/stackoverflow_survey/audit.py)

Question: did our feature engineering discard signal, leaving every model with the same limited inputs? Each alternative was scored with 5-fold CV repeated 3 times on `X_train + X_val` (`X_test` not used). Values are mean ROC-AUC on `y_happy`; these models use their own settings, so compare rows with each other, not with the tables above.

| Features | Logistic regression | LightGBM |
|---|---:|---:|
| Current engineered features | 0.7155 | 0.7206 |
| Context problems as separate items | 0.7154 | 0.7206 |
| + pay relative to country and experience | 0.7155 | 0.7203 |
| + AI matrices item by item | 0.7168 | 0.7214 |
| + how the organisation handles AI | 0.7127 | 0.7201 |
| + AI workflow, AI mistakes, hours searching | 0.7144 | 0.7208 |
| + role activities, purchase role, side duties | 0.7199 | 0.7259 |
| Raw columns, no engineering (2,213 columns) | 0.6792 | 0.7294 |
| Current + all raw columns | 0.6806 | 0.7301 |

- **Preprocessing is not the bottleneck.** Raw data gains less than `0.01` with LightGBM. (Logistic regression does worse on 2,000+ sparse columns at this fixed regularisation.)
- **Signal is concentrated.** Removing `JobEase`, `JobDifficulty` and the AI flags costs `0.041`; demographics and job context `0.015`; `TechBudget` `0.008`; all AI variables `0.007`; pay `0.001`; tech stack `0.001`.
- **The target is noisy.** Regression on the 0-10 score explains about `19%` of its variance.
- **Optional:** `RoleFunctions`, `PurchasePower` and `EmploymentAddl` add about `0.005`. Not adopted.

---

## 5. Final Refit & Phase 5 Handoff

- **Final Model Refit:** `LightGBM (leaves=15, min_child=40)` refit on **`X_train + X_val`** (`15,100` rows) in **`1.061 seconds`**, threshold **`0.49`**.
- **Artifact Saved:** `models/happiness_model.joblib` (git-ignored).
- **Next Phase (`feat/evaluation`):** Open the untouched held-out **`X_test`/`y_test`** (`n = 3,776`, `20%`) once to answer **Q3** (final Accuracy, Precision, Recall, F1, ROC-AUC, Confusion Matrix, Calibration), **Q1** (Permutation Importance + Directional Log-Odds + Partial Dependence Plots), and **Q4** (The 2026 Developer Happiness Simulator).
