# Phase 5: Evaluation (CRISP-DM)

> **Notebook:** [`notebooks/05_evaluation.ipynb`](../../notebooks/05_evaluation.ipynb) (`22` cells, `0` errors, `0` warnings)  
> **Reusable Module:** [`src/stackoverflow_survey/evaluation.py`](../../src/stackoverflow_survey/evaluation.py) ([`tests/test_evaluation.py`](../../tests/test_evaluation.py) — `22/22` total `pytest` tests passing)  
> **Split Discipline (`60/20/20`):** The locked Phase 4 `LightGBM (leaves=15, min_child=40)` model (refit on `X_train + X_val`, `n = 15,100`, threshold `0.49`) was evaluated **once** on the previously untouched held-out **`X_test` / `y_test`** (`n = 3,776`, `22.25%` Happy). No hyperparameters or thresholds were changed after opening `X_test`.

---

## 1. Q3 — Held-Out Test Set Performance & Calibration (`X_test` / `y_test`)

> **Technique Note — Held-Out Evaluation & Balanced-Weight Calibration:** Evaluating the locked pipeline once on `X_test` gives an unbiased estimate of real-world generalization. Because `22.25%` of developers are Happy, we track `ROC-AUC`, `PR-AUC`, `Precision`, `Recall`, and `F1` alongside `Accuracy`, and inspect probability calibration (`Brier Score`, `ECE`, quantile reliability curve). Note that `class_weight="balanced"` intentionally shifts raw predicted scores upward toward `0.50` to boost Recall while preserving ROC-AUC ranking.

![Held-Out Test ROC, Precision-Recall, Confusion Matrix, and Calibration](../../reports/figures/eval_01_test_roc_pr_cm_calibration.png)

| Model (Fit on `X_train + X_val`) | Threshold | Test ROC-AUC | Test PR-AUC | Test Brier | Test Acc | Test Prec | Test Recall | Test F1 | TP / FP / FN / TN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **LightGBM (leaves=15, min_child=40)** | 0.49 | **0.7179** | **0.4271** | **0.2042** | 0.6597 | **0.3549** | **0.6476** | **0.4585** | 544 / 989 / 296 / 1,947 |
| **LogReg (alpha=30)** | 0.50 | 0.7102 | 0.4139 | 0.2144 | 0.6541 | 0.3487 | 0.6393 | 0.4513 | 537 / 1,003 / 303 / 1,933 |
| **Dummy (Majority)** | 0.50 | 0.5000 | 0.2225 | 0.2225 | 0.7775 | 0.0000 | 0.0000 | 0.0000 | 0 / 0 / 840 / 2,936 |

- **Generalization Confirmed:** `LightGBM` held-out ROC-AUC (`0.7179`) matches its 5-fold CV mean (`0.7174 ± 0.0177`) almost to the fourth decimal place and nearly doubles `PR-AUC` over the `Dummy` baseline (`0.4271` vs. `0.2225`), catching **`64.8%` of Happy developers** (`544 / 840`).
- **Calibration Note:** Due to `class_weight="balanced"`, raw `LightGBM` scores average `0.4356` vs. the `0.2225` true base rate (`ECE = 0.2131`), while rising monotonically across quantile bins. For production probability outputs, post-hoc Platt/isotonic calibration on `X_val` would align the mean without altering `ROC-AUC`.

---

## 2. Subgroup & Error Audit (`X_test` / `y_test`)

![Subgroup ROC-AUC Audit across WorkSetting, ICorPM, and TechBudget](../../reports/figures/eval_02_subgroup_performance.png)

- **`WorkSetting`:** Strongest on **`Remote` (`0.7424` AUC, `n = 1,334`)** and **`In-person` (`0.7287`, `n = 617`)**; lowest on **`Hybrid (leans heavy to in-person)` (`0.6514`, `n = 737`)**. **`Your choice (very flexible)`** has the highest actual Happy rate (`27.6%`, `F1 = 0.5110`).
- **`ICorPM`:** Consistent across `Individual contributor` (`0.7100`, `n = 1,874`), `Senior/staff IC` (`0.7273`, `n = 1,204`), and `Both manager & IC` (`0.7161`, `n = 577`, highest actual Happy rate `29.5%`). Pure `People manager` (`n = 107`, `2.8%` of test set) drops to `0.5931` AUC—flagged as a low-sample boundary condition.
- **`TechBudget`:** Stable ranking (`0.6678–0.7269` AUC) across all four groups, while actual Happy rates swing from **`30.6%`** (`Increased`) to **`14.0%`** (`Decreased`).

---

## 3. Q1 — Most Important Features, Meanings & Directional Effects

> **Technique Note — Held-Out Permutation Importance + Directional Log-Odds + 1D PDPs:** Permuting each of the 46 pipeline input features on `X_test` (10 repeats) measures model-agnostic `ROC-AUC` drop at the parent survey-question level; `LogReg (alpha=30)` odds ratios (`exp(coef)`) provide directionality; and 1D Partial Dependence Plots trace marginal probability curves across numeric/ordinal scales.

![Top 15 Permutation Importance and Directional Log-Odds](../../reports/figures/eval_03_feature_importance_and_logodds.png)

| Rank | Feature | Plain-English Meaning | Test ROC-AUC Drop (Mean ± SD) |
|---:|---|---|---:|
| 1 | `JobEase` | Biggest factor that made the developer's job *easier* in the past 6 months | `+0.0479 ± 0.0060` |
| 2 | `JobDifficulty` | Biggest factor that made the developer's job *harder* in the past 6 months | `+0.0345 ± 0.0046` |
| 3 | `TechBudget` | Whether the organization's tech/engineering budget grew, held flat, or shrank | `+0.0197 ± 0.0034` |
| 4 | `Country` | Developer's country of residence | `+0.0062 ± 0.0009` |
| 5 | `work_exp` | Years of professional work experience | `+0.0055 ± 0.0024` |
| 6 | `log_comp_usd` | Annual total compensation (`log1p` USD, clipped `$1k–$500k`) | `+0.0047 ± 0.0020` |
| 7 | `ai_sentiment_ord` | Overall favorability toward AI tools (`1 = Very unfavorable` to `5 = Very favorable`) | `+0.0037 ± 0.0014` |
| 8 | `org_size_ord` | Company headcount tier (`1 = Solo` to `8 = 10,000+`) | `+0.0037 ± 0.0011` |
| 9 | `Role` | Primary developer role (e.g., full-stack, back-end, executive, front-end) | `+0.0037 ± 0.0009` |
| 10 | `mean_ai_sat_score` | Average reported AI impact on job satisfaction (`AISat_1..7`, `-2` to `+2`) | `+0.0034 ± 0.0012` |

- **Strongest Positive Drivers (`LogReg` Odds Ratio `> 1`):** *"Nothing has made my job harder"* (`OR = 1.90`), *"Supportive teammates, managers, or mentors"* (`OR = 1.67`), **Increased `TechBudget`** (`OR = 1.47`), Senior executive/researcher roles (`OR = 1.40–1.43`), **Independent contractor/freelancer** (`OR = 1.36`), and *"Enough time, staffing, or resources"* (`OR = 1.36`).
- **Strongest Negative Drivers (`LogReg` Odds Ratio `< 1`):** *"Nothing has made my job easier"* (`OR = 0.49`), *"Lack of support from teammates or managers"* (`OR = 0.57`), *"Leadership activity or organizational changes"* (`OR = 0.62`), Front-end developer role (`OR = 0.66`), and **Decreased `TechBudget`** (`OR = 0.68`).

![1D Partial Dependence Plots for Top Numeric and Ordinal Drivers](../../reports/figures/eval_04_partial_dependence.png)

- **1D PDP Spans on `X_test`:** `mean_ai_sat_score` (`+13.2 pp`), `log_comp_usd` (`+10.3 pp`), `ai_sentiment_ord` (`+7.5 pp`), and `org_size_ord` (`+4.9 pp`, peaking in solo/small orgs).

---

## 4. Q4 — Creative Predictive Scenario: "The 2026 Developer Happiness Simulator"

> **Technique Note — Counterfactual Persona Simulation (Correlation vs. Causation):** Starting from the median/mode developer in `X_train + X_val` (**Baseline Score = `19.1%`**, whose mode answers reflect *"Nothing has made my job easier"* and *"Unclear priorities"*), we override realistic workplace/career levers and score each persona with our locked `LightGBM` model. Shifts reflect *observational survey associations* (not causal guarantees) on balanced-weight propensity scores.

![The 2026 Developer Happiness Simulator](../../reports/figures/eval_05_happiness_simulator.png)

| Scenario | Predicted Score | Shift vs. Baseline (`Δ pp`) | Predicted Class (`thr = 0.49`) |
|---|---:|---:|---|
| **Baseline Persona** (Median/Mode 2026 Dev) | 19.1% | 0.0 pp | Not Happy |
| 1. Pure Pay Raise (`$250k USD` alone) | 22.0% | +2.9 pp | Not Happy |
| 3. Growing Tech Budget + Flexible Work | 24.9% | +5.8 pp | Not Happy |
| 4. AI Enthusiast (Very Favorable + High AI Sat) | 25.9% | +6.7 pp | Not Happy |
| 2. Going Solo ("Company of One" + Remote) | 29.0% | +9.8 pp | Not Happy |
| 5. Supportive Team + No Major Job Friction | **73.7%** | **+54.6 pp** | **Happy** |
| 6. "Thriving 2026 Workplace" (Team + Budget + AI + Flex) | **81.4%** | **+62.3 pp** | **Happy** |
| 7. "Burnout Trap" (Unclear Priorities + Cut Budget + In-Person + Unfav AI) | 10.4% | -8.7 pp | Not Happy |

- **Headline Insight for the Blog Post:** In 2026, fixing everyday workplace friction (supportive teammates/managers + clear priorities) is associated with **nearly 19× the happiness lift** of a pure raise to `$250k` alone (`+54.6 pp` vs. `+2.9 pp`).

---

## 5. Phase 6 Handoff (`docs/deployment-blog`)

All four business questions (**Q1–Q4**) are now backed by verified, reproducible evidence and publication-ready charts in `reports/figures/`. Phase 6 will synthesize these findings into a concise, non-technical Data Science Blog Post (`docs/crisp-dm/06-deployment.md`) and finalize `README.md` before merging `develop` → `main`.
