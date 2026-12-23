# Phase 2: Data Understanding (CRISP-DM)

> **Notebook:** [`notebooks/02_data_understanding.ipynb`](../../notebooks/02_data_understanding.ipynb)  
> **Data Loader Module:** [`src/stackoverflow_survey/data.py`](../../src/stackoverflow_survey/data.py) ([`tests/test_data.py`](../../tests/test_data.py) — 5/5 passing)  
> **Raw Dataset:** `data/raw/2026/survey_results_public.csv` (SHA-256 verified) & `survey_results_schema.csv`

---

## 1. Dataset Acquisition & Structural Audit

- **Dimensions:** `30,903` valid respondents × `212` columns (`212` matching schema rows).
- **Encoding & Parsing:** Loaded with `encoding="utf-8-sig"` and `na_values=["NA"]` to strip the upstream UTF-8 BOM and parse literal `"NA"` values cleanly.
- **All-Null Columns (6):** `JobDifficultyAI_8`, `JobDifficultyAI_9`, `JobDifficultyAI_10`, `JobEaseAI_7`, `JobEaseAI_9`, `JobEaseAI_10` (100% missing due to survey skip logic; will be dropped automatically in Phase 3).
- **Survey Funnel Drop-Off:**
  - Core demographics (`Age`, `Employment`, `CodeMain`, `Education`): **99.5%–100.0%** (`30,761–30,903`)
  - Work & Role (`Role`, `WorkSetting`, `WorkExp`): **79.6%–83.4%** (`24,602–25,767`)
  - Geography & Org (`Country`, `OrgSize`): **68.3%–69.2%** (`21,115–21,370`)
  - Job Satisfaction (`JobSat`): **61.1%** (`18,876`)
  - AI & Tech (`AISentiment`, `AITrust`, `LanguagesHaveWorkedWith`): **45.1%–46.7%** (`13,924–14,428`)
  - Compensation (`ConvertedCompYearly`): **43.7%** (`13,507`)
  - Daily AI Hours (`AIDaily`): **35.2%** (`10,877`)

![2026 Stack Overflow Survey — Response Funnel Across Key Columns](../../reports/figures/eda_01_survey_funnel.png)

---

## 2. Benchmark Validation Against `survey.stackoverflow.co/2026`

Local CSV distributions match Stack Overflow's official 2026 published figures within `0.0` percentage points, confirming our parsing and denominator conventions:

| Metric | Local CSV (%) | Official 2026 Report (%) | Diff (pp) |
|---|---:|---:|---:|
| `JobSat` Happy (`9–10`) | 22.2% | 22.2% | 0.0 |
| `JobSat` Complacent (`7–8`) | 45.1% | 45.1% | 0.0 |
| `JobSat` Not Happy (`0–6`) | 32.6% | 32.6% | 0.0 |
| `OrgSize`: Just me (solo/freelancer) | 10.5% | 10.5% | 0.0 |
| `WorkSetting`: Remote | 34.8% | 34.8% | 0.0 |
| `AISentiment`: Favorable (Very + Somewhat) | 62.0% | 62.0% | 0.0 |
| `AITrust`: Trust only when easily verifiable | 48.0% | 48.0% | 0.0 |

*Key schema discovery:* Stack Overflow's 2026 "Happy / Complacent / Not Happy" buckets map to `JobSat` scores `9–10` / `7–8` / `0–6` (not `8–10`), and 2026 replaced legacy `MainBranch` / `Employment` strings with clean single-select values (`CodeMain` and `Employment`).

---

## 3. Target Variable Deep Dive (`ConvertedCompYearly`)

### 3.1 Raw Outliers & Population Filtering
> **Technique Note — `log1p` Transformation:** `log1p(x) = ln(1 + x)` compresses extreme right-skewed values (like salaries spanning `$1k` to `$500k`) onto a roughly symmetric multiplicative scale where equal percentage jumps look equal. We use it because raw compensation is heavily right-skewed (`skew = 1.66`), and we want to check whether log-scaling stabilizes variance for exploration and modeling.

- **Raw `ConvertedCompYearly` (`n = 13,507`):** Ranges from `$1` to `$31,919,350` (`506` rows `< $1,000`; `104` rows `> $500,000`; `26` rows `> $1,000,000`), confirming the schema warning that chart eligibility filters are not applied.
- **Filtered Modeling Cohort (`n = 12,023`):**
  - `Employment` $\in$ `{"Employed", "Independent contractor, freelancer, or self-employed"}`
  - `CodeMain != "I do not create code"`
  - `$1,000 <= ConvertedCompYearly <= $500,000`
  - **Distribution:** Median **`$85,096`**, Mean **`$98,976`**, raw skewness `1.66`. Modeling `log1p(ConvertedCompYearly)` compresses the right tail and captures multiplicative salary effects.

![Filtered Annual Compensation and Log-Transformed Distribution](../../reports/figures/eda_02_compensation_distribution.png)

### 3.2 Selection Bias Check
Comparing active coders who reported compensation (`n = 12,402` with non-missing `WorkExp`) vs. those who did not (`n = 8,354`):
- **Median `WorkExp`:** `13.0` years (reported) vs. `12.0` years (missing).
- **Mean `WorkExp`:** `14.97` years (reported) vs. `14.54` years (missing).
- *Conclusion:* Minimal experience-based reporting bias, though geographic and privacy non-response remains a documented caveat.

---

## 4. Key Exploratory Findings for Business Question Q2 (Unusual / Creative Insights)

### Insight 1 — The Autonomy vs. Paycheck Trade-Off (`OrgSize` Paradox)

> **Technique Note — Mann-Whitney U Test:** A non-parametric rank-based test that compares whether one group's values tend to be systematically higher than another's without assuming a bell-curve (normal) distribution. We use it instead of a standard t-test because developer compensation is strongly right-skewed with outliers. Here, we test whether the median pay gap between solo developers (`Just me`) and mega-corp developers (`10,000+`) is statistically real rather than random sampling noise.

![The Autonomy vs. Paycheck Trade-Off: Pay Rises with Org Size, Happiness Falls](../../reports/figures/eda_03_orgsize_pay_vs_happiness.png)

| Organization Size | `n` | Median Comp (USD) | Median `WorkExp` | Happy at Work (`JobSat` 9–10) |
|---|---:|---:|---:|---:|
| **Just me (Solo/Freelancer)** | 633 | **$60,000** | **19.0 yrs** | **35.2%** |
| Less than 20 employees | 1,868 | $66,499 | 12.0 yrs | 25.2% |
| 20 to 99 employees | 2,231 | $78,000 | 12.0 yrs | 21.5% |
| 100 to 499 employees | 2,216 | $85,296 | 13.0 yrs | 19.1% |
| 500 to 999 employees | 822 | $88,708 | 14.0 yrs | 20.6% |
| 1,000 to 4,999 employees | 1,587 | $89,845 | 13.0 yrs | 19.1% |
| 5,000 to 9,999 employees | 639 | $96,669 | 15.0 yrs | 20.7% |
| **10,000 or more employees** | 1,866 | **$109,612** | 14.0 yrs | **17.5%** |

- **Finding:** Compensation rises monotonically with company size (Mann-Whitney U test: Solo vs. 10,000+ employees, $p = 6.17 \times 10^{-39}$), yet **job happiness moves in the exact opposite direction**. Solo developers—despite earning ~45% less at the median—are **2× more likely to be Happy at work** (`35.2%` vs. `17.5%`) and are far more experienced (median `19` yrs).

---

### Insight 2 — The Seniority–AI Paradox & Daily AI Usage

> **Technique Note — Chi-Square Test of Independence ($\chi^2$):** Compares the observed counts in a contingency table (here, experience band × AI favorable yes/no) against the counts expected if the two variables were completely unrelated. We use it because both variables are categorical, and we want to prove whether higher AI favorability among senior developers is a genuine population pattern rather than coincidence.

![Seniority-AI Paradox and Daily AI Usage vs. Median Compensation](../../reports/figures/eda_04_seniority_ai_paradox.png)

- **Seniority–AI Paradox ($\chi^2 = 249.26$, $p = 9.47 \times 10^{-54}$):** Contrary to the assumption that younger developers embrace AI most, AI favorability climbs monotonically with experience:
  - `1–5 yrs` (`n = 3,306`): **53.3%** favorable
  - `6–10 yrs` (`n = 2,608`): **59.2%** favorable
  - `11–15 yrs` (`n = 2,371`): **64.0%** favorable
  - `16+ yrs` (`n = 5,546`): **69.5%** favorable
- **Daily AI Usage vs. Pay:** Developers using AI **4+ hours/day** (`n = 2,284`) report a median salary of **$94,394** (and **25.0%** Happy) vs. **$79,160** for `<1 hour and not every day` (`n = 410`)—a **+19.2%** median pay gap.

---

### Insight 3 — The Polyglot Plateau

![The Polyglot Plateau: Earnings Flatten Beyond 3-4 Languages](../../reports/figures/eda_05_polyglot_plateau.png)

| Languages Used (`LanguagesHaveWorkedWith`) | `n` | Median Comp (USD) | Median `WorkExp` |
|---|---:|---:|---:|
| 1–2 languages | 771 | $76,766 | 13.0 yrs |
| 3–4 languages | 1,939 | $85,251 | 14.0 yrs |
| 5–6 languages | 2,477 | $85,296 | 13.0 yrs |
| 7–9 languages | 2,242 | $88,041 | 13.0 yrs |
| 10+ languages | 1,011 | $85,296 | 12.0 yrs |

- **Finding:** Median pay jumps from **$76,766** (1–2 languages) to **$85,251** (3–4 languages), then **flattens completely** through 10+ (`$85,296`) languages—suggesting that *which* stack and *where* you work matter far more than accumulating raw language counts.

---

## 5. Deeper Correlation & Driver Analysis

### 5.1 Spearman Correlation Matrix (Numeric & Ordinal Features)

> **Technique Note — Spearman Rank Correlation ($\rho$):** Replaces raw values with their ranks before measuring correlation (`-1` to `+1`), capturing any consistent upward or downward (monotonic) trend—even if it is non-linear. We use it instead of Pearson correlation because survey features mix skewed numerics (`ToolCount`, `WorkExp`) with ordered scales (`OrgSize`, `AISentiment`, `JobSat`). We are finding out which numeric and ordinal variables move most strongly with **pay** vs. **job satisfaction**.

![Spearman Correlation Matrix — 2026 Active Developer Cohort](../../reports/figures/eda_06_correlation_heatmap.png)

| Feature | Spearman $\rho$ with `Log Comp` | Spearman $\rho$ with `JobSat` |
|---|---:|---:|
| `YearsCode` | **+0.390** | +0.106 |
| `WorkExp` | **+0.385** | +0.109 |
| `OrgSize` (ordinal) | **+0.221** | **-0.082** |
| `ToolCount` | **+0.208** | +0.015 |
| `AIToolCount` | +0.101 | +0.020 |
| `JobSat` / `Log Comp` | +0.089 | +0.089 |
| `AISentiment` (ordinal) | +0.030 | **+0.209** |
| `AIDaily` (ordinal) | +0.067 | +0.037 |
| `# Cloud Platforms` | +0.080 | -0.022 |
| `# Languages` | +0.036 | +0.011 |

- **Key Finding:** Experience (`YearsCode`, `WorkExp`), company size (`OrgSize`), and `ToolCount` are the strongest numeric/ordinal correlates of **pay**. For **job satisfaction**, **`AISentiment` ($\rho = +0.209$)** is the **#1 strongest numeric/ordinal correlate**—more than **2.3× stronger** than pay ($\rho = +0.089$)—while `OrgSize` correlates **negatively** ($\rho = -0.082$).

---

### 5.2 Work Setting & Career Track (`WorkSetting` & `ICorPM`)

![Work Setting and Career Track: Pay vs. Happiness](../../reports/figures/eda_07_worksetting_and_track.png)

| Work Setting | `n` | Median Comp (USD) | Mean `JobSat` | % Happy (`9–10`) |
|---|---:|---:|---:|---:|
| **Remote** | 4,352 | **$96,669** | 6.94 | **23.6%** |
| Hybrid (Flexible) | 2,082 | $85,096 | 6.90 | 17.8% |
| Your Choice (Very Flexible) | 1,488 | $82,996 | **7.09** | 23.0% |
| Hybrid (In-Person Leaning) | 2,498 | $81,884 | 6.93 | 18.7% |
| In-Person | 1,598 | $59,578 | 6.83 | 22.1% |

| Career Track (`ICorPM`) | `n` | Median Comp (USD) | Mean `JobSat` | % Happy (`9–10`) |
|---|---:|---:|---:|---:|
| **People Manager** | 331 | **$102,355** | 7.11 | 23.9% |
| **Senior / Staff IC** | 4,233 | **$98,418** | 6.99 | 21.4% |
| **Player-Coach (Both Manager & IC)** | 1,814 | $96,000 | **7.24** | **26.8%** |
| Individual Contributor | 5,616 | $70,000 | 6.79 | 19.2% |

- **Findings:** **Remote** pays **+62%** more than **In-person** (`$96.7k` vs. `$59.6k`) and leads in `% Happy` (`23.6%`), while **Hybrid** roles have the lowest `% Happy` (`17.8%–18.7%`). On the career track, **Senior/Staff ICs** earn within `4%` of **People Managers**, while **Player-Coaches** are the happiest group (`26.8%` Happy, mean `7.24`).

---

### 5.3 Role & Industry Pay-vs.-Happiness Quadrants

![Developer Roles and Industries: Pay vs. Happiness Quadrants](../../reports/figures/eda_08_role_industry_quadrant.png)

- **Roles (`n >= 150`):**
  - *High Pay & High Happiness:* **Senior Executives** (`$125.1k`, `39.6%` Happy), **Software/Solutions Architects** (`$102.4k`, `23.5%`), **AI/ML Engineers** (`$94.3k`, `23.7%`), **DevOps** (`$85.2k`, `23.7%`).
  - *Highest Pay:* **Engineering Managers** (`$133.8k`, `21.4%` Happy).
  - *High Happiness / Lower Pay:* **Academic Researchers** (`$62.5k`, `29.6%` Happy).
  - *Lowest on Both:* **Front-End Developers** (`$70.3k`, `15.2%` Happy).
- **Industries (`n >= 250`):** **Fintech** (`$106.4k`) leads compensation, whereas **Education** (`26.4%` Happy), **Engineering/Applied R&D** (`24.0%`), and **Software Development** (`23.7%`) lead happiness.

---

### 5.4 What Actually Drives Unhappiness? (`JobDifficulty` & `AISentiment`)

![Workplace Friction and AI Sentiment vs. Job Satisfaction](../../reports/figures/eda_09_jobsat_drivers.png)

| Top Job Difficulty Reported (`n >= 200`) | `n` | Mean `JobSat` | % Happy (`9–10`) | % Not Happy (`0–6`) |
|---|---:|---:|---:|---:|
| **Lack of support from teammates, managers, or mentors** | 512 | **6.00** | **10.7%** | **49.6%** |
| **Leadership activity or organizational changes** | 1,558 | **6.22** | **13.0%** | **46.8%** |
| Inefficient processes, workflows, or coordination | 1,891 | 6.69 | 16.8% | 38.3% |
| Unclear priorities or requirements | 2,104 | 6.95 | 19.6% | 31.4% |
| Not enough time, staffing, or resources | 1,698 | 7.13 | 23.1% | 28.3% |
| **Nothing has made my job harder in the past 6 months** | 1,027 | **8.13** | **42.1%** | **10.9%** |

- **Finding:** **Human & organizational friction—not pay or tools—drives the 2026 unhappiness wave**, producing a **>2.1-point swing** on the 0–10 `JobSat` scale (`6.00` vs. `8.13`). Simultaneously, developers with positive AI sentiment are substantially happier than AI skeptics ($\rho = +0.209$).

---

### 5.5 Degree vs. Experience Crossover & Geography

![Degree vs. Experience Crossover and Top 10 Countries Median Pay](../../reports/figures/eda_10_degree_experience_and_country.png)

| `WorkExp` Band | Bachelor's | Master's | PhD / Prof. | Some College / No Degree |
|---|---:|---:|---:|---:|
| `1–3 yrs` | $35,356 | $50,000 | **$70,914** | $31,844 |
| `4–7 yrs` | $59,924 | $61,413 | **$69,265** | $42,298 |
| `8–12 yrs` | **$92,120** | $79,610 | $85,296 | $77,316 |
| `13–20 yrs` | **$105,199** | $97,079 | $96,669 | $85,296 |
| `21+ yrs` | **$125,000** | $106,398 | $102,355 | $95,758 |

- **Findings:**
  - **Degree vs. Experience Crossover:** PhD/Master's holders out-earn Bachelor's holders early in their careers (`1–3 yrs`), but Bachelor's overtakes both by `8–12 yrs` globally (partially confounded by country mix such as US vs. Europe, which Phase 4 modeling will control for directly).
  - **Geography Multiplier:** Across the top 10 countries by respondent count, median pay spans nearly **8×**—from **India (`$19,847`)** to the **United States (`$152,181`)**—confirming `Country` will be one of the top predictive features in Phase 4.

---

## 6. Confirmed Decisions Heading Into Phase 3 (Data Preparation)

1. **Primary ML Target Confirmed:** `log1p(ConvertedCompYearly)` regression on the filtered `n = 12,023` active-coder cohort (strong geographic + experience + org-size + work-setting + track + AI-usage signal), paired with a companion **Top-Quartile Earner** binary classifier so both regression ($R^2$, MAE, MedAE, RMSE, Within-±25%) and classification (Accuracy, Precision, Recall, F1, ROC-AUC) metrics are reported cleanly.
2. **Exact Phase 3 Cleaning Rules:**
   - Drop 6 all-null columns and leakage columns (`Compensation`, `Currency`, `ResponseId`).
   - Encode top-K multi-select features (`LanguagesHaveWorkedWith`, `CloudPlatHaveWorkedWith`, `DatabasesHaveWorkedWith`, `WebFrameworkHaveWorkedWith`, `LLMHaveWorkedWith`, `AICodeAgentHaveWorkedWith`) + engineered breadth counts.
   - Apply explicit ordinal encodings (`Education`, `OrgSize`, `Age`, `AIDaily`, `AISentiment`), rare-country grouping (`min_count = 50`), and leak-free `ColumnTransformer` imputation fit strictly on `X_train`.
