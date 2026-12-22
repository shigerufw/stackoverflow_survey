# Phase 1: Business Understanding (CRISP-DM)

> **Project:** Stack Overflow Developer Survey 2026 — Exploratory Analysis & Predictive Modeling (Udacity Data Science Blog Post Project)  
> **Dataset:** Stack Overflow Developer Survey 2026 (16th Annual Edition)  
> **Last Updated:** 2026-12-22

---

## 1. Business Objective & Project Context

### 1.1 Background
The software engineering landscape shifted dramatically in 2026: AI coding assistants and agents became daily infrastructure for **73%** of developers, solo/freelancer ("company of one") organizations more than doubled year-over-year (**4% → 10.5%**), and yet reported developer job satisfaction fell (**22.2% Happy**, **32.6% Not Happy**).

This project applies the **CRISP-DM (Cross-Industry Standard Process for Data Mining)** methodology to the **2026 Stack Overflow Developer Survey** public dataset (`n = 30,903` valid respondents across 169 countries, 103 questions, 212 tabular columns, 467 technologies). The goal is to combine rigorous exploratory data analysis (EDA) with an interpretable, tabular `scikit-learn` machine learning model to uncover what drives developer outcomes in 2026 and communicate those findings clearly to a non-technical audience.

### 1.2 Core Deliverables (Udacity Project Specification)
1. **Public GitHub Repository:**
   - Clean, PEP8-compliant, executable Jupyter notebooks following CRISP-DM (`notebooks/01_*` through `05_*`) backed by reusable, tested Python modules in `src/stackoverflow_survey/` and `tests/`.
   - Complete `README.md` covering libraries used, project motivation, repository file map, summary of findings & model metrics, and Stack Overflow dataset acknowledgments.
   - Full CRISP-DM phase documentation in `docs/crisp-dm/01-*` through `06-*`.
2. **Data Science Blog Post (Non-Technical Audience):**
   - Engaging title and hero visual, concise (~200–500 words per Udacity guidance, well-spaced paragraphs separated by charts/tables from `reports/figures/`).
   - Explicitly answers the 4 core business questions without heavy technical jargon (saving implementation details for GitHub).

---

## 2. Core Business Questions (Q1–Q4)

This project is explicitly structured around four core questions required to guide exploration, modeling, evaluation, and storytelling:

| ID | Core Business Question | Analytical / ML Approach | Primary Evidence & Visuals |
|---|---|---|---|
| **Q1** | **What are the most important features of the data set, what do they mean, and how do they drive the predicted outcome?** | Train interpretable & ensemble tabular models; compute **Permutation Importance** on the held-out test set, **Partial Dependence Plots (PDPs)**, and regularized linear (`Ridge` / `LogisticRegression`) directional coefficients. | Ranked feature importance bar chart, PDP curves for top numeric/ordinal features (`WorkExp`, `OrgSize`, `ToolCount`, `Country`), plain-English feature glossary. |
| **Q2** | **What unusual, or creative, insights are you able to gather from the data set?** | Targeted EDA, subgroup cross-tabulations, and non-parametric statistical tests (Mann-Whitney U / Kruskal-Wallis) testing counterintuitive 2026 hypotheses validated against `survey.stackoverflow.co/2026`. | Multi-panel comparative charts testing the 2026 paradoxes listed in Section 2.1 below. |
| **Q3** | **How accurate is the model that you have trained to predict the data in the data set?** | Compare a disciplined progression (`Dummy` baseline → `Ridge`/`LogisticRegression` → `RandomForest` → `HistGradientBoosting`) via 5-fold CV and an untouched 20% test split. | Model comparison table ($R^2$, MAE, MedAE, RMSE, Within-±25% accuracy; plus Accuracy, Precision, Recall, F1, ROC-AUC on companion classification), residual & actual-vs-predicted plots. |
| **Q4** | **What will happen in a creative, predictive, scenario using the model that you have trained?** | Construct realistic counterfactual developer personas ("what-if" scenarios) and run predictions through the trained pipeline to quantify predicted outcome shifts. | Waterfall / side-by-side scenario comparison chart with plain-language interpretation and correlation-vs-causation caveat. |

### 2.1 Candidate Unusual / Creative Insights to Explore in Phase 2 (Q2 Hypotheses)
Grounded in the official 2026 published results (`https://survey.stackoverflow.co/2026`):

1. **The "Seniority–AI Paradox":** Conventional wisdom assumes junior developers embrace AI most, yet 2026 official results show experienced developers (16+ yrs) are **69% favorable** toward AI vs. only **53%** of early-career developers (1–5 yrs), and early-career devs trust AI less for important decisions (**4%** vs. **6.6%**). *Hypothesis to test:* Does experience amplify AI's productivity/compensation value because senior developers can better verify outputs (`AITrust`: 48% only trust when easily verifiable)?
2. **The "Company of One" Boom (4% → 10.5% in 1 Year):** Solo/freelancer `OrgSize` more than doubled YoY. *Hypothesis to test:* How do solo developers differ in `ConvertedCompYearly`, `WorkExp`, `AIDaily` (4+ hrs/day usage), and `JobSat` compared to mid-size and enterprise developers?
3. **The "Polyglot Paradox" (Stack Breadth vs. Niche Depth):** Does listing 10+ technologies in `LanguagesHaveWorkedWith` / `ToolCount` correlate with higher compensation, or do earnings plateau while specialized/high-leverage ecosystems (Cloud, Systems languages, Agentic AI tooling) drive the real premium?
4. **The 2026 Satisfaction Dip Amid Heavy AI Usage:** Despite 73% daily coding-assistant usage, `JobSat` happiness dropped from 24.5% (2025) to **22.2%** (2026) and unhappiness rose to **32.6%**, with **9.9%** of complacent developers citing *"AI automating the challenging parts of my job"*. *Hypothesis to test:* Is heavy AI usage (`AIDaily`) associated with higher pay but lower or polarized `JobSat`?
5. **The Degree vs. Experience Crossover:** Does the compensation gap across `Education` levels shrink or disappear after 5–8 years of `WorkExp`?

---

## 3. Situation Assessment

### 3.1 Data Inventory & Official Sources
- **Official Results Portal:** `https://survey.stackoverflow.co/2026` (chapters: `/work`, `/ai`, `/technology`, `/knowledge`, `/community`, `/methodology`; each also exposes a `.md` endpoint).
- **Official GitHub Archive:** `https://github.com/StackExchange/Survey/tree/main/packages/archive/2026`
- **Archived 2026 Question Bank (YAML + branching logic):** `https://github.com/StackExchange/Survey/tree/releases/2026/questions`
- **License:** Open Database License (ODbL) 1.0; cell contents under Database Contents License (DbCL) 1.0. Required attribution: *Stack Overflow Developer Survey*, Stack Exchange Inc.

| File | Size | SHA-256 | Notes |
|---|---:|---|---|
| `survey_results_public.csv` | 122,407,316 bytes (~116.7 MB) | `ad520b4d5d71f240141e63f0d6f81a3b1898cbdc69efe9ea985496533b15fc2c` | **30,903 rows × 212 columns**, UTF-8 with BOM (`utf-8-sig`), literal `NA` for missing. Stored via Git LFS. |
| `survey_results_schema.csv` | 93,937 bytes (~91.7 KB) | `0892967cacdac5cdd1a7668de6f5edd8947bcc0ab204b7ec3e2d81084eb00b63` | 212 rows mapping `column, qid, qname, question, type, sub, sq_id, source_columns, transformation, nonmissing`. |
| `json/*.json` (7 files) | ~4.2 MB total | — | Pre-aggregated chapter JSONs (`work`, `ai`, `technology`, `knowledge`, `community`, `methodology`) useful for validating local EDA. |

### 3.2 2026 Dataset Structure (Exact Schema Summary)
The 212 columns span 6 survey blocks:
1. **Identifiers & Qualifications (2 cols):** `ResponseId` (30,903), `Age` (30,903).
2. **Work, Identity, Skills & Compensation (48 cols):** `CodeMain`, `Education`, `LearnCode`, `LearnAI`, `Employment`, `EmploymentAddl`, `ICorPM`, `WorkSetting`, `YearsCode`, `WorkExp`, `Role`, `RoleFunctions`, `OrgSize`, `TechBudget`, `PurchasePower`, `Industry`, `JobSat` (0–10, `n=18,876`), `JobSatComplacent`, `JobEase`, `JobDifficulty`, `ToolCount`, `Gender`, `Country` (`n=21,370`), `Currency`, `Compensation`, `ConvertedCompYearly` (`n=13,507`).
3. **Technology (42 cols):** `TechDropDown`, plus `;`-separated `HaveWorkedWith` / `WantToWorkWith` / `Admired` (+ AI/Agentic variants) for `Languages`, `CodeTest`, `Databases`, `CloudPlat`, `WebFramework`, `DevIDE`, `CommPlat`, `LLM`, `KnowMgmt`, `EntSearch`, `SecOps`, plus `BuildTool`, `BuildToolAI`, `Disruption`.
4. **Community (8 cols):** `SOAccount`, `SOYears`, `SOChange`, `Answers`, `AnswersTrust`, `CommunityType`, `CommunityGap`, `CommunitySkills`.
5. **AI & AI Agents (57 cols):** `AISelect`, `AIFreq_1..4`, `AIDaily` (`n=10,926`), `AISentiment` (`n=14,428`), `AIComplex`, `AITrust` (`n=14,304`), `AIWork*`, `AIToolCount`, `AIToolSwitch`, `AIImpact_1..7`, `AISat_1..7`, `AIRetain`, agentic stack (`AIMem`, `AIOrch`, `AIObs`, `AICodeAgent`, `AINoCode`, `AIAutomate`), `AIUse`, `AIAvoid`, `AIAdopt`, `AIToken`, `AICost*`.
6. **Knowledge, Trust & Context (55 cols):** `KnowledgeQ`, `KnowledgeAcc_1..15`, `KnowledgeTime_1..15`, `KnowledgeSource_1..15`, `KnowledgeSourceAI`, `KnowAgentDelegate`, `KnowledgeA`, `TrustReason`, `KnowAgentTrust`, `ContextSelect`, `ContextProblems`, `ContextFreq`, `ContextWork`.

**Numeric columns (9 total):** `ResponseId`, `YearsCode`, `WorkExp`, `JobSat`, `ToolCount`, `Compensation`, `AIToolCount`, `KnowledgeA`, `ConvertedCompYearly`.

### 3.3 Constraints, Assumptions & Risks

| Risk / Constraint | Impact | Mitigation Plan |
|---|---|---|
| **Git LFS download trap** (`raw.githubusercontent.com` returns 130-byte pointer) | Pipeline fails to load CSV | Download via `curl -fSL "https://github.com/StackExchange/Survey/raw/refs/heads/main/packages/archive/2026/..."` and verify SHA-256 checksums. |
| **UTF-8 BOM & literal `"NA"` missingness** | Column 1 header becomes `\ufeffResponseId`; numeric cols parse as strings | Always load with `pd.read_csv(..., encoding="utf-8-sig", na_values=["NA"])`. |
| **Survey funnel drop-off** (`30,903` → `18,876` `JobSat` → `13,507` `ConvertedCompYearly`) | Potential selection bias in modeled subset | Document missingness rates explicitly; compare respondent profiles of target-present vs. target-missing cohorts in Phase 2. |
| **Unfiltered compensation outliers** (`ConvertedCompYearly` schema explicitly notes *"chart eligibility filters are not applied"*) | Severe skew / distorted RMSE and linear coefficients | Restrict modeling to employed full-time professional developers; apply & document a transparent USD bounds filter (e.g., `$1,000–$500,000` or country-aware trimming) and model `log1p(ConvertedCompYearly)`. |
| **6 all-null matrix columns** (`JobEaseAI_7/9/10`, `JobDifficultyAI_8/9/10`) | Wasted features / imputer warnings | Automatically drop 100%-missing columns in `src/stackoverflow_survey/preprocessing.py`. |
| **Target leakage** (`Compensation` & `Currency` directly generate `ConvertedCompYearly`) | Artificially inflated $R^2$ | Explicitly drop `Compensation`, `Currency`, and `ResponseId` before modeling. |
| **Udacity tabular-only constraint** | Out-of-scope NLP/image models not allowed | Stick strictly to tabular numeric/categorical features and `scikit-learn` (`requirements.txt`). |
| **Correlation vs. Causation in Q4 scenarios** | Misleading blog takeaways | Clearly frame counterfactual predictions as *model-estimated associations* conditioned on survey patterns, not guaranteed causal lifts. |

---

## 4. Data Mining / Machine Learning Goals

### 4.1 Problem Framing Options & Primary Selection

| Dimension | **Option A (Primary): Annual Compensation Regression** | **Option B (Alternative / Companion): High Job Satisfaction Classification** |
|---|---|---|
| **Target Column (2026)** | `ConvertedCompYearly` (modeled as `np.log1p(ConvertedCompYearly)`) | `JobSat` (0–10 scale; binary `Happy = (JobSat >= 8)` matching SO's 22.2% Happy tier, or `JobSat >= 7`) |
| **Non-Missing Rows** | `n = 13,507` (before full-time/outlier filtering) | `n = 18,876` |
| **Task Type** | Supervised Regression | Supervised Binary Classification |
| **Expected Signal** | **Strong** ($R^2 \approx 0.55\text{–}0.70$ on log-USD from `Country`, `WorkExp`, `OrgSize`, `Role`, `WorkSetting`, tech & AI stack) | **Moderate** (ROC-AUC $\approx 0.68\text{–}0.76$; subjective target, sensitive to workplace friction cols) |
| **Blog Post Appeal (Q1 & Q4)** | **Highest** — concrete USD figures and intuitive % salary shifts for counterfactual scenarios | High 2026 topicality (why happiness fell to 22.2% amid AI boom), though counterfactual deltas are probabilities |

**Recommended Strategy (to be confirmed after Phase 2 EDA):**
1. **Primary ML Model — Option A (Compensation Regression):** Predict `log1p(ConvertedCompYearly)` for employed, full-time professional developers. Back-transform predictions via `expm1()` for USD-denominated interpretability.
2. **Rubric-Proofing Companion Evaluation:** Because Udacity's instructions mention *"overall accuracy, recall, and other evaluation scores"*, include **either**:
   - A lightweight companion binary classifier on the exact same feature pipeline predicting **Top-Quartile Earner** (`ConvertedCompYearly >= Q75`), reporting **Accuracy, Precision, Recall, F1, and ROC-AUC** alongside regression metrics, **OR**
   - Pivot to **Option B (`JobSat`)** if Phase 2 EDA reveals stronger/cleaner signal or greater storytelling interest after inspecting the raw 2026 distributions.

### 4.2 Candidate Feature Groups (2026 Exact Columns)
- **Experience & Demographics:** `WorkExp`, `YearsCode`, `Age`, `Education`, `Country` (rare countries grouped into `"Other"` or cross-fitted `TargetEncoder`), `CodeMain`.
- **Role & Organization:** `Role`, `ICorPM`, `OrgSize`, `Industry`, `WorkSetting`, `TechBudget`, `ToolCount`.
- **Technology Stack (Top-K multi-select `;` encoding + breadth counts):** `LanguagesHaveWorkedWith`, `CloudPlatHaveWorkedWith`, `DatabasesHaveWorkedWith`, `WebFrameworkHaveWorkedWith`, `DevIDEHaveWorkedWith`, engineered `num_languages`, `num_cloud_platforms`, `tech_stack_breadth`, `uses_big3_cloud`.
- **2026 AI Adoption & Tooling:** `AIDaily`, `AISentiment`, `AITrust`, `AIToolCount`, `LLMHaveWorkedWith`, `AICodeAgentHaveWorkedWith`.

### 4.3 Candidate Models (`scikit-learn`)
1. **Floor Baseline:** `DummyRegressor(strategy="median")` (or `DummyClassifier(strategy="most_frequent")`).
2. **Interpretable Linear Baseline:** `Ridge` (or `LogisticRegression(class_weight="balanced")`) with `StandardScaler`.
3. **Bagged Ensemble:** `RandomForestRegressor` (or `RandomForestClassifier`).
4. **Primary Tabular Candidate:** `HistGradientBoostingRegressor` (or `HistGradientBoostingClassifier`).

### 4.4 Planned Creative Predictive Scenarios (Q4 Candidates)
- **Scenario 1 — "The 2026 Career Upgrade Simulator":** Start with a realistic mid-career developer persona (e.g., 5 yrs `WorkExp`, Full-Stack `Role`, Hybrid `WorkSetting`, 100–499 `OrgSize`, JS/TS/SQL stack) and simulate 4 counterfactual moves: (a) adding Cloud + AI/Agentic tooling, (b) switching to Full Remote at a 1,000+ org, (c) going solo ("Company of One"), and (d) advancing to 10 yrs `WorkExp` + Senior/Lead `ICorPM`.
- **Scenario 2 — "Same 2026 AI-Ready Developer, Five Countries":** Hold skills, experience, and org size constant and compare predicted compensation across 5–6 global hubs (e.g., United States, Germany, UK, Brazil, India) × Remote vs. In-person.

---

## 5. Success Criteria

### 5.1 Technical / ML Success Criteria
- **Zero data leakage:** All imputation, encoding, scaling, and feature selection wrapped inside `sklearn.pipeline.Pipeline` + `ColumnTransformer` fit strictly on the 80% training split.
- **Clear lift over baseline:** Best model substantially outperforms `DummyRegressor` and beats the linear `Ridge` baseline on 5-fold CV and held-out test set ($R^2 \ge 0.55$ on log-USD; strong reduction in USD MAE/MedAE; companion classifier Recall & ROC-AUC clearly above majority baseline).
- **Reproducibility:** Fixed `random_state=42`, `pytest` unit tests passing for `src/stackoverflow_survey/`, PEP8 compliance (`black`, `flake8`), all notebooks executing cleanly top-to-bottom in the `uv` environment.

### 5.2 Business & Udacity Rubric Success Criteria
- All **4 core business questions (Q1–Q4)** explicitly stated and answered with publication-ready visuals saved in `reports/figures/` and supporting statistics.
- Every categorical encoding and missing-value strategy documented with clear rationale in `docs/crisp-dm/03-data-preparation.md` and `notebooks/03_data_preparation.ipynb`.
- Blog post draft in `docs/crisp-dm/06-deployment.md` is accessible to non-technical readers, concise (~200–500 words body), well-spaced with visuals, and free of unexplained jargon.

---

## 6. Initial Project Plan (CRISP-DM Roadmap)

| CRISP-DM Phase | Key Activities | Repo Deliverables | Git Branch Pattern |
|---|---|---|---|
| **1. Business Understanding** *(Current)* | Read Udacity brief, research 2026 SO survey & schema, define Q1–Q4, ML targets, success criteria, and agentic workflow. | `docs/crisp-dm/01-business-understanding.md`, `.agents/guides/001-guide-task-start-research.md` | `docs/business-understanding` → PR to `develop` |
| **2. Data Understanding** | Download 2026 CSV + schema into `data/raw/2026/`, verify SHA-256, audit 212 columns, missingness funnel, distributions, outliers, and cross-check stats vs. `survey.stackoverflow.co/2026`; test Q2 creative hypotheses. | `notebooks/02_data_understanding.ipynb`, `docs/crisp-dm/02-data-understanding.md`, `src/stackoverflow_survey/data.py`, `reports/figures/eda_*.png` | `feat/data-understanding` → PR to `develop` |
| **3. Data Preparation** | Implement population filter, outlier bounds, leakage removal, multi-select top-K encoder, ordinal mappings, missing-value imputation, and stratified train/test split; write unit tests. | `src/stackoverflow_survey/preprocessing.py`, `src/stackoverflow_survey/features.py`, `tests/test_preprocessing.py`, `notebooks/03_data_preparation.ipynb`, `docs/crisp-dm/03-data-preparation.md` | `feat/data-preparation` → PR to `develop` |
| **4. Modeling** | Train & cross-validate `Dummy`, `Ridge`, `RandomForest`, `HistGradientBoosting` (primary regression + companion classifier); tune best candidate. | `src/stackoverflow_survey/modeling.py`, `notebooks/04_modeling.ipynb`, `docs/crisp-dm/04-modeling.md` | `feat/modeling` → PR to `develop` |
| **5. Evaluation** | Evaluate on untouched 20% test set (Q3), run Permutation Importance & PDPs (Q1), execute counterfactual predictive scenarios (Q4), and export final charts. | `notebooks/05_evaluation.ipynb`, `docs/crisp-dm/05-evaluation.md`, `reports/figures/model_*.png` | `feat/evaluation` → PR to `develop` |
| **6. Deployment & Communication** | Draft & polish non-technical blog post, finalize `README.md` per Udacity rubric, verify end-to-end notebook execution, publish blog post, and merge `develop` → `main`. | `docs/crisp-dm/06-deployment.md`, `README.md`, published blog post | `docs/deployment-blog` → PR to `develop` → PR `develop` to `main` |
