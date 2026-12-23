# Phase 3: Data Preparation (CRISP-DM)

> **Notebook:** [`notebooks/02_data_preparation.ipynb`](../../notebooks/02_data_preparation.ipynb)  
> **Reusable Modules:** [`src/stackoverflow_survey/features.py`](../../src/stackoverflow_survey/features.py), [`src/stackoverflow_survey/preprocessing.py`](../../src/stackoverflow_survey/preprocessing.py)  
> **Unit Tests:** [`tests/test_preprocessing.py`](../../tests/test_preprocessing.py) (`16/16` total tests passing; `black` & `flake8` clean)

---

## 1. Target Cohort & Strict Leakage Removal

> **Technique Note — Target Leakage Crosstab Check:** A cross-tabulation checks whether a candidate feature's values (or even its presence/absence) only occur for specific values of the target `y`. We run this check before modeling because survey skip-logic often creates follow-up questions asked *only* to a subset of respondents based on their `JobSat` answer. Here, we are proving whether `JobSatComplacent` leaks the target `JobSat` and must be excluded.

- **Target Cohort (`n = 18,876`):** Filtered from `30,903` raw respondents by keeping only rows with non-missing `JobSat` (`0–10` scale). **The target `y` is never imputed.**
  - **Primary Target (`y_happy`):** `1` if `JobSat >= 9` (**Happy**, `4,199` rows, `22.25%`), `0` otherwise (`77.75%`).
  - **Companion Robustness Targets:** `y_unhappy = (JobSat <= 6)` (**Not Happy**, `6,161` rows, `32.64%`) and 3-tier `jobsat_tier` (`Happy` / `Complacent` / `Not Happy`, matching `survey.stackoverflow.co/2026`).
- **Strict Target Leakage & Exclusion List (`LEAKAGE_AND_DROP_COLS`):**
  1. **`JobSatComplacent` (Deterministic Leakage):** Verified via crosstab that all `8,312` non-null entries occur **exclusively** when `JobSat == 7` or `JobSat == 8` (`0` non-null rows for `0–6` or `9–10`). Dropping it prevents trivial cheating.
  2. **6 All-Null Matrix Columns:** `JobDifficultyAI_8..10`, `JobEaseAI_7/9/10` (`100%` missing due to survey skip logic).
  3. **ID & Redundant Raw Currency Columns:** `ResponseId`, `Compensation` (raw local currency), `Currency` (superseded by USD-normalized `ConvertedCompYearly` + `Country`).

---

## 2. Feature-by-Feature Effect Size Audit

> **Technique Note — Eta-Squared ($\eta^2$) & Kruskal-Wallis $H$ Test:**
> - **How they work:** **$\eta^2$** measures the percentage of total variance in `JobSat` explained by differences across a feature's category means (`SS_between / SS_total`), while **Kruskal-Wallis $H$** is a non-parametric multi-group rank test checking whether at least one category's `JobSat` distribution differs significantly from the others.
> - **Why we use them:** `JobSat` is a bounded, skewed `0–10` score (not normally distributed), and we want a fair, model-agnostic ranking across categorical features with different numbers of levels (including `'Missing'`).
> - **What we are finding out:** Which single-select survey questions carry the strongest real signal for predicting developer happiness—and which have near-zero signal (`LearnCode`, $\eta^2 = 0.00\%$) and can be pruned.

Every single-select feature was evaluated against `JobSat` with `"Missing"` retained as an explicit category (grouping rare levels `< 50` into `"Other"`), revealing both low-null and high-null predictors with strong explanatory power:

![Top 18 Single-Select Predictors of JobSat](../../reports/figures/prep_01_feature_effect_sizes.png)

- **Top 5 Single-Select Predictors by $\eta^2$:**
  1. `JobEase` (`2.4%` null) — **$\eta^2 = 7.38\%$**, Kruskal-Wallis $H = 1,255.2$
  2. `JobDifficulty` (`3.9%` null) — **$\eta^2 = 4.98\%$**, $H = 1,026.3$
  3. `TechBudget` (`0.5%` null) — **$\eta^2 = 3.72\%$**, $H = 697.2$
  4. `AISentiment` (`33.8%` null) — **$\eta^2 = 2.51\%$**, $H = 489.3$
  5. `ContextFreq` (`33.1%` null) — **$\eta^2 = 2.05\%$**, $H = 345.6$

---

## 3. Preserving High-Null Columns as Signal (Missingness-as-Signal)

> **Technique Note — Present-vs.-Missing Shift Test (Mann-Whitney U):** Splits each high-null column (`20%–95%` missing) into two groups—respondents who answered (`Present`) vs. those who skipped (`Missing`)—and compares their `JobSat` distributions with a non-parametric Mann-Whitney U test. We use this instead of blindly dropping columns above an arbitrary null threshold because survey non-response is often *informative* (caused by skip logic or respondent behavior). We are proving whether missingness itself carries predictive signal worth preserving as a binary `0/1` flag or explicit `'Missing'` category.

Instead of blindly discarding columns with `30%–85%` missing values, we tested whether **Present vs. Missing** segments `JobSat` significantly (Mann-Whitney U test). As shown below, missingness carries real behavioral and structural signal:

![Missingness-as-Signal: High-Null Columns Carry Real Happiness Signal](../../reports/figures/prep_02_missingness_signal.png)

- **`ConvertedCompYearly` (`32.1%` null):** Non-reporters are **`+3.3 pp` happier** (`24.5%` vs. `21.2%`, $\Delta = -0.15$ `JobSat`). We retain **both** clipped `log1p(ConvertedCompYearly)` (median-imputed) **and** a binary `reported_compensation` indicator.
- **`AIDaily` (`48.9%` null), `LLMAdmired` (`66.0%` null), `KnowMgmtAdmired` (`79.2%` null):** Present cohorts average `+0.18` to `+0.21` higher `JobSat` — preserved via binary flags (`uses_ai_daily`, `has_admired_llm`, `has_admired_knowmgmt`).
- **Conditional AI Follow-Ups (`JobEaseAI_*` / `JobDifficultyAI_*`, `80–94%` null):** Collapsed into `ai_helped_ease_job` and `ai_caused_job_difficulty`, which are `1` **only for a "Yes" answer**. The `+0.48/+0.51` and `-0.31` shifts in the chart reflect whether the follow-up was *asked* (driven by `JobEase` / `JobDifficulty`), not AI: among those asked, "Yes" and "No" have nearly the same `% Happy` (`26.3%` vs. `25.7%` for ease; `18.6%` vs. `21.4%` for difficulty).
- **Sparse Likert Matrix Blocks (`AISat_1..7` & `AIImpact_1..7`, `42–45%` null):** Mapped to numeric scales (`-2..+2` and `-1..+2`) and averaged row-wise into `mean_ai_sat_score` and `mean_ai_impact_score` (median-imputed with missingness indicators inside `ColumnTransformer`).

---

## 4. Deep Dive on Newly Discovered Top Predictors (`TechBudget` & `ContextFreq`)

![Org Tech Budget and Missing Context Frequency vs. Developer Happiness](../../reports/figures/prep_03_techbudget_and_context_happiness.png)

| `TechBudget` | `n` | % Happy (`9–10`) | % Not Happy (`0–6`) |
|---|---:|---:|---:|
| **Decreased** | 3,260 | **13.9%** | **46.8%** |
| I don't know | 6,139 | 19.4% | 34.7% |
| Stayed the same | 5,239 | 24.1% | 29.3% |
| **Increased** | 4,152 | **30.6%** | **22.7%** |

| `ContextFreq` (Lacks Context at Work) | `n` | % Happy (`9–10`) | % Not Happy (`0–6`) |
|---|---:|---:|---:|
| **Never** | 129 | **40.3%** | 27.1% |
| **Rarely** | 2,126 | **29.9%** | **23.0%** |
| Sometimes | 5,444 | 22.3% | 28.7% |
| Often | 2,953 | 17.8% | 37.6% |
| **Very often** | 1,532 | **18.5%** | **46.5%** |

- **Takeaways:** Developers at organizations with an **increasing tech budget** are **2.2× more likely to be Happy** (`30.6%` vs. `13.9%`) and **half as likely to be Not Happy** (`22.7%` vs. `46.8%`). Similarly, developers who **very often** lack context experience **double the unhappiness rate** (`46.5%` vs. `23.0%` for Rarely).

---

## 5. Summary of Transformations & Leak-Free Pipeline

> **Technique Note — Leak-Free `ColumnTransformer` & Stratified Train/Test Split:**
> - **How it works:** We split the dataset `60/20/20` *first* using **stratified sampling** (preserving identical Happy / Complacent / Not Happy proportions in both splits), then fit every data-dependent transformer (`SimpleImputer`, `StandardScaler`, `RareCategoryGrouper`, `MultiSelectTopKEncoder`) **strictly on `X_train`** and only call `.transform()` on `X_val` and `X_test`.
> - **Why we use it:** Fitting imputers, scalers, or category-frequency cutoffs on the full dataset leaks test-set information into training and inflates evaluation scores. Adding `add_indicator=True` on numeric imputation also lets the model learn whether a missing value itself is informative.
> - **What we are guaranteeing:** A clean, reproducible, zero-NaN numeric matrix (`263` features) with zero data leakage and unbiased test metrics in Phase 4–5.

All transformations are implemented in `src/stackoverflow_survey/features.py` and `src/stackoverflow_survey/preprocessing.py`:

| Feature Group | Count (Input) | Transformation & Rationale |
|---|---:|---|
| **Numeric & Ordinal** (`NUMERIC_FEATURES`) | 19 | Clip extreme bounds (`ConvertedCompYearly` `$1k–$500k` + `log1p`; `WorkExp` `0–55`; `ToolCount` `0–50`); convert `YearsCode` into `pre_career_coding_yrs = YearsCode - WorkExp` to reduce collinearity; map ordered strings (`OrgSize`, `Age`, `Education`, `AIDaily`, `AISentiment`, `AIComplex`, `ContextFreq`); `num_context_problems` excludes "I usually have the context I need" and "Not applicable"; collapse `AISat_1..7` & `AIImpact_1..7` into row means; `SimpleImputer(strategy="median", add_indicator=True)` + `StandardScaler()` fit strictly on `X_train`. |
| **Binary Signals** (`BINARY_SIGNAL_FEATURES`) | 9 | Deterministic `0/1` indicators preserving high-null signal (`reported_compensation`, `uses_ai_daily`, `answered_ai_block`, `has_admired_llm`, `has_admired_knowmgmt`, `ai_helped_ease_job`, `ai_caused_job_difficulty`, `uses_big3_cloud`, `uses_coding_agent`). |
| **Nominal Categoricals** (`NOMINAL_FEATURES`) | 14 | `RareCategoryGrouper(min_count=50)` (fit strictly on `X_train`; maps `NaN -> "Missing"` and infrequent/unseen categories `-> "Other"`) followed by `OneHotEncoder(handle_unknown="ignore")` (**without `drop="first"`** so L2 regularization treats all categories symmetrically, tree splits & Permutation Importance remain directly interpretable, and unseen categories never collide with a dropped reference level). |
| **Multi-Select (`;`)** (`MULTISELECT_FEATURES`) | 4 | `MultiSelectTopKEncoder(top_k=10)` fit strictly on `X_train` for `LanguagesHaveWorkedWith`, `CloudPlatHaveWorkedWith`, `LLMHaveWorkedWith`, and `AICodeAgentHaveWorkedWith` (40 binary columns; `NaN -> 0`). |

### Final Prepared Dataset Verification
- **Stratified 60/20/20 Train / Validation / Test Split** (stratified on 3-tier `jobsat_tier`, `random_state=42`):
  - **Training (`X_train`, `y_train`):** `11,325` rows (`60%`, `0` NaNs, `22.25%` Happy, `32.64%` Not Happy) — model fitting & CV.
  - **Validation (`X_val`, `y_val`):** `3,775` rows (`20%`, `0` NaNs, `22.25%` Happy, `32.64%` Not Happy) — model selection, hyperparameter & threshold tuning.
  - **Held-Out Test (`X_test`, `y_test`):** `3,776` rows (`20%`, `0` NaNs, `22.25%` Happy, `32.65%` Not Happy) — strictly untouched until Phase 5 Evaluation.

---

## 6. Sanity, Confounding, & Correlation-vs.-Causation Verification

Before modeling, we explicitly audited our findings for **confounding** and **residual leakage** (*correlation $\neq$ causation*):

![Sanity, Confounding, and Single-Feature Leakage Audit](../../reports/figures/prep_04_confounding_and_leakage_audit.png)

1. **`reported_compensation` Is Partially Confounded by `Employment`:** Overall, non-reporters appear `+3.3 pp` happier, but restricting to `Employed` developers only shrinks that gap to **`+1.3 pp`** (`21.1%` vs. `19.8%`). Freelancers/self-employed developers (`n = 3,260`) are much happier (`32.5%`) and report annual salary far less often (`52.6%` vs. `72.3%`). We keep `Employment` explicitly in `X` and never interpret salary non-reporting as causal.
2. **The `OrgSize` Paradox Survives Controlling for Experience:** Even restricted strictly to veterans (`WorkExp >= 16 yrs`), solo developers (`39.6%` Happy, `n = 883`) remain nearly **2× as happy** as `10,000+` enterprise developers (`21.7%`, `n = 1,140`). *Causality caveat:* Self-selection likely contributes (experienced developers who value autonomy and have strong client pipelines choose solo work).
3. **`TechBudget` and `AISentiment` Carry Independent Signal:** Within every budget tier, `Very favorable` AI developers are substantially happier (`21.3%` vs. `7.8%` when budgets decreased; `39.4%` vs. `24.6%` when budgets increased). *Causality caveat:* Positive AI sentiment may reflect unobserved traits (career optimism, healthy team culture) rather than AI directly causing happiness.
4. **Zero Residual Leakage Confirmed:** A single-feature ROC-AUC scan across all `263` preprocessed features on `X_train` found a maximum single-feature AUC of **`0.5774`** (`num__ai_sentiment_ord`)—confirming no hidden skip-logic leakage remains.
5. **Phase 4 Structural-Only Ablation Plan:** Because `JobEase` and `JobDifficulty` are contemporaneous self-reported perceptions (potential reverse causality), Phase 4 (`feat/modeling`) will train and evaluate **both** the full 263-feature pipeline and a **Structural-Only ablation** (excluding `JobEase` and `JobDifficulty`) for complete transparency.
