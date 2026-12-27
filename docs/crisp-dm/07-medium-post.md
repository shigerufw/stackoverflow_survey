> `DATA SCIENCE · 2026 DEVELOPER SURVEY`  
> *Estimated read time: ~13 minutes*  
> *Tags: `Data Science` · `Software Engineering` · `Machine Learning` · `Developer Experience` · `Artificial Intelligence`*

# Hi, How Happy Are You?

### Everyone talked about AI in the 2026 Stack Overflow Developer Survey. I went back into the raw data to ask a quieter question: why are only 22% of developers happy at work?

---

Every year, the [Stack Overflow Developer Survey](https://survey.stackoverflow.co/2026) lands in our feeds and sets off the same round of hot takes. Which language won? Which framework is fading? How much are engineers making?

In 2026, the official report had an obvious headline: AI stopped being an experiment. Across **30,903 respondents in 169 countries**, **73%** now use AI coding assistants or agents every day. **62%** view AI tools favorably, though nearly half (**48%**) only trust the output when they can verify it easily. Meanwhile, solo developers and freelancers (the "company of one") more than doubled in a single year, jumping from **4% to 10.5%**.

Those are genuinely useful findings, especially around AI adoption and independent work.

Yet while reading the official chapters, I kept coming back to a quieter number sitting in the work section. Despite faster tools and wider autonomy, job satisfaction fell again. Out of **18,876 developers** who rated their job satisfaction from 0 to 10, only **22.2%** landed in the Happy tier (9 or 10), down from **24.5%** in 2025. Another **45.1%** sat in the middle ("Complacent," scores 7–8), and **32.6%** were outright Not Happy (0–6). Nearly one in ten complacent developers (**9.9%**) even cited *"AI automating the challenging parts of my job."*

The official report covers the mainstream tech trends well, especially AI. What it leaves mostly unexplored is how people actually feel about their work and what separates the happy fifth from everyone else.

So I downloaded the [public 2026 dataset](https://github.com/StackExchange/Survey/tree/main/packages/archive/2026) (`30,903` rows, `212` columns, `467` technologies) and ran a full study following the **CRISP-DM** process: exploring the data, testing counterintuitive hypotheses, training and auditing six machine learning models, building a counterfactual "Happiness Simulator," and serving the final model with FastAPI.

Here is what the data showed, along with two traps it nearly caught me in.

---

## Before Any Machine Learning: Four Surprises in the 2026 Data

Before training a single model, I checked our local CSV against seven published benchmarks on [survey.stackoverflow.co/2026](https://survey.stackoverflow.co/2026). Every one matched to 0.0 percentage points. I also checked survey drop-off: `30,903` people answered demographics, `18,876` rated job satisfaction, `13,507` shared pay, and `10,877` reported daily AI usage. Median work experience barely moved between responders and non-responders (`13.0` vs. `12.0` years), so the drop-off was mild.

For salary comparisons, I filtered to active employed or self-employed coders reporting between `$1,000` and `$500,000` USD (`n = 12,023`, median **$85,096**). Because salaries are right-skewed, I used rank-based tests (**Mann-Whitney U** for two groups, **Chi-Square** for category links, and **Spearman rank correlation** $\rho$ for monotonic trends) plus a `log1p` transform (`ln(1 + x)`) so percentage jumps behave evenly.

Four patterns stood out right away.

### 1. Big companies pay more; small ones feel better

If you only looked at paychecks, joining a 10,000+ employee company looks like an easy win. Median pay climbs steadily with company size, from **$60,000** for solo developers (`n = 633`) to **$109,612** at 10,000+ employee enterprises (`n = 1,866`, Mann-Whitney U $p = 6.17 \times 10^{-39}$).

Happiness moves the other way.

![The Autonomy vs. Paycheck Trade-Off across organization sizes](../../reports/figures/eda_03_orgsize_pay_vs_happiness.png)
*Median pay rises from $60k solo to $109.6k at 10,000+ person companies, while the share of Happy developers drops in half from 35.2% to 17.5%.*

Solo developers earn roughly 45% less at the median, yet **35.2%** report being Happy, twice the **17.5%** rate at mega-corps. Across all company sizes, organization size correlates positively with pay ($\rho = +0.221$) and negatively with job satisfaction ($\rho = -0.082$).

### 2. Senior engineers like AI more than juniors do

You might expect early-career developers to be the biggest AI fans. The 2026 data says the opposite ($\chi^2 = 249.26$, $p = 9.47 \times 10^{-54}$).

![The Seniority-AI Paradox and daily AI usage pay gap](../../reports/figures/eda_04_seniority_ai_paradox.png)
*AI favorability rises steadily with experience, from 53.3% among 1–5 year developers to 69.5% among veterans with 16+ years, and heavy daily AI users earn 19.2% more at the median.*

Only **53.3%** of developers with 1–5 years of experience view AI favorably, compared with **69.5%** of veterans with 16+ years. Early-career engineers are also less willing to trust AI on important decisions (**4%** vs. **6.6%**). That fits the official survey's trust finding: experienced engineers have stronger mental models for spotting when an AI tool is subtly wrong. Meanwhile, heavy daily AI users (`4+ hrs/day`) earn a median **$94,394** versus **$79,160** for occasional users, a **19.2%** gap.

### 3. Hybrid work lands in an awkward middle

**Remote** developers (`n = 4,352`) lead both median pay (**$96,669**, 62% above In-Person's **$59,578**) and happiness (**23.6%** Happy). Developers whose employers give them true flexibility (**"Your choice"**) post the highest average satisfaction score (**7.09** out of 10).

**Hybrid** workers finish last on happiness: **17.8%** for flexible hybrid and **18.7%** for in-person-leaning hybrid, trailing even full In-Person (**22.1%**). Half-measures appear to inherit commuting friction without full remote freedom.

### 4. Collecting languages plateaus fast, and human friction beats salary

Learning more programming languages helps early on. Median pay rises from **$76,766** (1–2 languages) to **$85,251** (3–4 languages), then flattens completely (`$85,296` even for 10+ languages; $\rho = +0.036$). Career track showed a similar surprise: **Senior/Staff ICs** (`$98,418`) earn within 4% of **People Managers** (`$102,355`), while **Player-Coaches** who both code and manage are the happiest track of all (**26.8%** Happy).

On numeric and ordinal correlations with `JobSat`, **AI sentiment** ($\rho = +0.209$) was more than **2.3× stronger** than **log salary** ($\rho = +0.089$). On workplace friction (`JobDifficulty`), reporting *"Lack of support from teammates, managers, or mentors"* dragged average satisfaction down to **6.00** (**10.7%** Happy, **49.6%** Not Happy), compared with **8.13** (**42.1%** Happy) when nothing had made work harder in the past six months.

---

## How We Built the Model (and Two Traps We Caught)

Single-variable charts can mislead when factors overlap. Do solo developers feel happier because of autonomy, or because they have 19 years of median experience? Does pay look weak only because geography confounds it?

To untangle those effects, I framed a binary classification task on all **18,876** respondents who answered `JobSat`: predicting whether a developer is **Happy (`JobSat >= 9`, 22.25% of the sample)**.

Before fitting a single algorithm, data preparation paid for itself twice by catching two sneaky traps.

### Trap 1: The column that cheated

During feature screening, `JobSatComplacent` showed an absurdly strong signal. A crosstab revealed why: all **8,312** non-null values in `JobSatComplacent` exist *exclusively* when `JobSat` is 7 or 8, with zero rows for 0–6 or 9–10. It was a follow-up question shown only to complacent respondents. Leaving it in would have let any model cheat while learning nothing real. I dropped it immediately, along with `ResponseId`, raw `Compensation`/`Currency`, and six 100%-empty matrix columns.

### Trap 2: Skip-logic masquerading as an AI signal

A subtler bug appeared in the conditional AI follow-up questions (`JobEaseAI_*` and `JobDifficultyAI_*`, 80–94% empty). Having a non-null answer there shifted `JobSat` by `+0.48` to `+0.51` points, which looked like AI boosting happiness. Checking the survey's branching logic told a different story: those questions were only *asked* if a developer first picked a reason in `JobEase` or `JobDifficulty`. Among people actually asked the follow-up, answering "Yes, AI helped" versus "No, AI was not a reason" produced almost the same happiness rate (**26.3%** vs. **25.7%**). Fixing our engineered flags (`ai_helped_ease_job`, `ai_caused_job_difficulty`) to trigger only on explicit `"Yes"` answers removed that phantom boost.

### Keeping the experiment honest

After confirming zero residual leakage (the highest single-feature ROC-AUC across all 263 final features was `0.5774`), I used a strict **60 / 20 / 20 stratified split** preserving identical Happy, Complacent, and Not Happy proportions in every slice:

- `X_train` (`11,325` rows, 60%) to fit all preprocessing and models.
- `X_val` (`3,775` rows, 20%) to compare models, tune hyperparameters, and select the decision threshold.
- `X_test` (`3,776` rows, 20%) kept completely sealed until final evaluation.

Every transformation (median imputation with missingness indicators, standard scaling, grouping rare categories under 50 rows into `"Other"`, and Top-K encoding for multi-select tech lists) lived inside a single scikit-learn `ColumnTransformer` fit strictly on `X_train`. Because skipping a question can itself carry signal (non-reporters of `ConvertedCompYearly` are `+3.3 pp` happier overall, partly because freelancers report salary less often), we kept binary indicators like `reported_compensation` and `uses_ai_daily`.

---

## Six Models, One Surprising Ceiling

With a **22.25%** positive class, raw accuracy misleads. A `Dummy` classifier that guesses "Not Happy" for everyone gets **77.75% accuracy** while catching **0% of happy developers**.

Instead, we trained every model with `class_weight="balanced"` (penalizing missed Happy developers proportionally more) and judged them on **ROC-AUC** (how well the model ranks Happy above Not Happy) and **PR-AUC** (how well it finds the 22.25% minority without drowning in false alarms).

We benchmarked six model families on `X_train` (5-fold cross-validation) and `X_val`, timing every run:

![6-Model Benchmark on y_happy comparing Validation vs 5-Fold CV ROC-AUC and Training Time](../../reports/figures/model_01_cv_comparison_and_time.png)
*All five real model families converge tightly around 0.71–0.72 ROC-AUC, well above the 0.50 Dummy baseline, while training in under 1.2 seconds.*

| Model | Val ROC-AUC (`X_val`) | 5-Fold CV ROC-AUC (`X_train`) | Val PR-AUC | Val F1 | Fit Time |
|---|---:|---:|---:|---:|---:|
| **LogisticRegression** | 0.7216 | 0.7068 ± 0.0185 | 0.4125 | 0.4635 | 0.19s |
| **XGBoost** | 0.7163 | 0.7110 ± 0.0131 | 0.4087 | 0.4628 | 0.38s |
| **HistGradientBoosting** | 0.7161 | 0.7066 ± 0.0182 | 0.4085 | 0.4553 | 0.84s |
| **LightGBM** | 0.7156 | 0.7087 ± 0.0207 | 0.4104 | 0.4516 | 1.18s |
| **RandomForest** | 0.7155 | 0.7081 ± 0.0199 | 0.4097 | 0.4062 | 0.49s |
| **Dummy (Majority)** | 0.5000 | 0.5000 ± 0.0000 | 0.2225 | 0.0000 | 0.15s |

After regularization tuning on `X_val`, **LightGBM (`leaves=15, min_child=40`)** edged into first at **0.7267** validation ROC-AUC (optimal F1 threshold **0.49**), right next to **Logistic Regression (`alpha=30`)** at **0.7251**. Statistically that `0.0016` gap is a tie, which let us keep `LightGBM` as our primary predictor and `LogReg` as a transparent companion for directional odds ratios.

### Why did every model stop around 0.72?

When five different algorithms hit the same ceiling, it is worth checking whether feature engineering discarded signal. I ran a **convergence audit** (3×5-fold CV on `X_train + X_val`, leaving `X_test` untouched). Passing all **2,213 raw, unengineered survey columns** into LightGBM added less than `0.01` ROC-AUC (`0.7294` vs. `0.7206`) and hurt Logistic Regression (`0.6792`). A continuous regression on the 0–10 `JobSat` score explained only **~19%** of its variance.

Preprocessing was not the bottleneck. Human happiness is noisy: a survey cannot see your morning commute, your personal life, or a rough meeting yesterday. Encouragingly, a **structural-only ablation** (dropping `JobEase`, `JobDifficulty`, and AI friction flags) still held `0.671–0.679` validation ROC-AUC, keeping about **80% of lift above random**, and a companion burnout model (`y_unhappy = JobSat <= 6`) reached `0.7297` ROC-AUC.

---

## Opening the Sealed Test Set: How Accurate Is the Model?

With `LightGBM (leaves=15, min_child=40)` refit on `X_train + X_val` (`15,100` rows in `1.06` seconds) and the threshold locked at `0.49`, we opened the untouched **3,776-developer test set (`X_test` / `y_test`)** once.

![Held-Out Test ROC, Precision-Recall, Confusion Matrix, and Calibration](../../reports/figures/eval_01_test_roc_pr_cm_calibration.png)
*On the untouched 3,776-developer test set, LightGBM reaches 0.7179 ROC-AUC and 0.4271 PR-AUC, catching 64.8% of Happy developers (544 of 840).*

| Model (`X_test`, `n = 3,776`) | Threshold | Test ROC-AUC | Test PR-AUC | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **LightGBM (`leaves=15, min_child=40`)** | 0.49 | **0.7179** | **0.4271** | 0.6597 | **0.3549** | **0.6476** | **0.4585** |
| **LogReg (`alpha=30`)** | 0.50 | 0.7102 | 0.4139 | 0.6541 | 0.3487 | 0.6393 | 0.4513 |
| **Dummy (Majority)** | 0.50 | 0.5000 | 0.2225 | 0.7775 | 0.0000 | 0.0000 | 0.0000 |

Held-out ROC-AUC (**0.7179**) matched our 5-fold cross-validation mean (**0.7174 ± 0.0177**) almost to the fourth decimal place. PR-AUC nearly doubled the Dummy baseline (**0.4271** vs. **0.2225**), catching **544 of 840 Happy developers** (`64.8%` Recall), with `LogReg` close behind at `0.7102`.

Two caveats showed up in diagnostics:

1. Because `class_weight="balanced"` up-weights the 22.25% class during training, raw outputs average `0.4356` instead of `0.2225` (`Brier = 0.2042`). The reliability curve rises smoothly, so the ranking is trustworthy, and post-hoc Platt or isotonic scaling can align the mean if exact probabilities are needed.
2. Performance held steady across `WorkSetting` (`Remote` `0.7424` AUC, `In-person` `0.7287`, `Hybrid in-person leaning` `0.6514`) and `TechBudget` (`0.6678–0.7269`), but dipped to `0.5931` on pure **People Managers** (`n = 107`, 2.8% of the test set), a small cohort whose daily work differs from coding ICs.

---

## What Actually Drives Developer Happiness?

To see which features matter most and in which direction, I combined three interpretability tools on `X_test`: **Permutation Importance** (shuffling one survey feature at a time across 10 repeats to measure `LightGBM`'s ROC-AUC drop), **LogReg Odds Ratios** (`OR > 1` lifts happiness odds; `OR < 1` lowers them), and **1D Partial Dependence Plots (PDPs)**.

![Top 15 Permutation Importance and Directional Log-Odds](../../reports/figures/eval_03_feature_importance_and_logodds.png)
*Held-out permutation importance (left) and LogReg log-odds (right) show that daily work ease/difficulty and engineering budget health outweigh salary and tech stack.*

Three features sit far ahead of everything else:

1. **`JobEase` (`+0.0479` ROC-AUC drop):** What made work *easier* in the past six months.
2. **`JobDifficulty` (`+0.0345`):** What made work *harder* in the past six months.
3. **`TechBudget` (`+0.0197`):** Whether engineering budgets grew (`30.6%` Happy), stayed flat (`24.6%`), or shrank (`14.0%`).

Only behind that trio do **`Country`** (`+0.0062`), **`work_exp`** (`+0.0055`), **`log_comp_usd`** (`+0.0047`), **`ai_sentiment_ord`** (`+0.0037`), **`org_size_ord`** (`+0.0037`), **`Role`** (`+0.0037`), and **`mean_ai_sat_score`** (`+0.0034`) appear. Specific languages or cloud platforms barely move the needle once workplace conditions are known.

Directional odds ratios make the picture concrete. Reporting *"Nothing has made my job harder"* (`OR = 1.90`), *"Supportive teammates, managers, or mentors"* (`OR = 1.67`), an **Increased** tech budget (`OR = 1.47`), independent contractor/freelancer status (`OR = 1.36`), and *"Enough time, staffing, or resources"* (`OR = 1.36`) push happiness up. Reporting *"Nothing has made my job easier"* (`OR = 0.49`), *"Lack of support from teammates or managers"* (`OR = 0.57`), *"Leadership activity or organizational changes"* (`OR = 0.62`), front-end developer role (`OR = 0.66`), and a **Decreased** tech budget (`OR = 0.68`) pull it down.

Partial dependence curves on `X_test` echoed the same ordering: sweeping `mean_ai_sat_score` from `-2` to `+2` shifted average predicted scores by **`+13.2 pp`**, compensation from `$20k` to `$300k` shifted them by **`+10.3 pp`**, AI sentiment added **`+7.5 pp`**, and smaller org sizes added **`+4.9 pp`**.

---

## The 2026 Developer Happiness Simulator

To turn those weights into concrete trade-offs, I built a counterfactual **"What-If" Simulator**. Starting from a single **Baseline Persona** (the median/mode developer in `X_train + X_val`, whose mode answers include *"Nothing has made my job easier"* and *"Unclear priorities or requirements"*), `LightGBM` predicts a **19.1%** happiness score (`Not Happy`).

Changing one realistic set of workplace levers at a time produced a sharp contrast:

![The 2026 Developer Happiness Simulator](../../reports/figures/eval_05_happiness_simulator.png)
*Counterfactual scenarios scored by the locked LightGBM model: supportive teammates and clear priorities lift the predicted score by +54.6 pp, nearly 19× the +2.9 pp lift from a pure $250k raise alone.*

| Scenario | Predicted Score | Shift vs. Baseline | Predicted Class (`thr = 0.49`) |
|---|---:|---:|---|
| **Baseline Persona** (Median/Mode 2026 Dev) | 19.1% | 0.0 pp | Not Happy |
| 1. Pure Pay Raise (`$250k USD` alone) | 22.0% | +2.9 pp | Not Happy |
| 2. Growing Tech Budget + Very Flexible Work | 24.9% | +5.8 pp | Not Happy |
| 3. AI Enthusiast (Very Favorable + High AI Sat) | 25.9% | +6.7 pp | Not Happy |
| 4. Going Solo ("Company of One" + Remote) | 29.0% | +9.8 pp | Not Happy |
| 5. Supportive Team + No Major Job Friction | **73.7%** | **+54.6 pp** | **Happy** |
| 6. "Thriving 2026 Workplace" (Team + Budget + AI + Flex) | **81.4%** | **+62.3 pp** | **Happy** |
| 7. "Burnout Trap" (Unclear Priorities + Cut Budget + In-Person + Unfav AI) | 10.4% | -8.7 pp | Not Happy |

Giving our baseline developer a **$250,000 salary** while leaving daily friction intact nudged the score by just **+2.9 percentage points** (`19.1% → 22.0%`). Replacing that friction with **supportive teammates and no major job obstacles** lifted it by **+54.6 percentage points** (`19.1% → 73.7%`), flipping the prediction to **Happy**, nearly **19×** the lift of pay alone. Adding a growing budget, flexible work, and positive AI experience reached **81.4%** (`+62.3 pp`), while the **Burnout Trap** fell to **10.4%** (`-8.7 pp`).

> **Correlation vs. causation:** A survey model measures *observational associations*, not randomized experiments. A `+54.6 pp` shift means developers with supportive teams and clear priorities are far more likely to be Happy in the 2026 survey, not that changing one factor in isolation guarantees that exact lift.

---

## Taking the Model Out of the Notebook

To make the model easy to test outside a notebook, I packaged the locked `LightGBM` pipeline, `0.49` threshold, `baseline_persona`, valid category options, and library version stamps into a self-contained `joblib` bundle (`561.9 KB`, git-ignored and regenerable from the raw CSV in ~2 seconds via `python -m stackoverflow_survey.serving`).

On top of that bundle sits a lightweight **FastAPI** service (`GET /health`, `GET /schema`, `POST /predict`). Callers only send the fields they want to customize (for example, `{"annual_comp_usd": 150000, "TechBudget": "Increased"}`), and omitted fields inherit the baseline persona automatically. Live HTTP checks inside our deployment notebook matched Phase 5 to four decimals (`19.13%` → `73.68%` → `81.42%`) at roughly **10 milliseconds per request**, backed by **32 passing `pytest` unit tests**.

---

## So, How Happy Are You?

It is easy to get swept up in the headline trends of a developer survey: new AI agents, shifting frameworks, rising solo rates. Those trends matter, and the 2026 official report documents them well.

When you step back and ask what actually makes engineers glad to open their laptops on a Monday morning, the answer is plain. AI tools and strong compensation help, especially when senior developers know how to steer them. Neither one rescues a developer stuck in unclear priorities, leadership churn, shrinking budgets, or an unsupportive team.

If you want to inspect all seven notebooks (`01` through `07`), reproduce every chart, or spin up the FastAPI Happiness Simulator locally to test your own scenario, the full repository is open on GitHub: **[github.com/shigerufw/stackoverflow_survey](https://github.com/shigerufw/stackoverflow_survey)**.

---

## References & Further Reading

- **Official 2026 Results Portal:** Stack Overflow, *2026 Developer Survey* — [https://survey.stackoverflow.co/2026](https://survey.stackoverflow.co/2026)
- **Official 2026 Public Dataset Archive:** Stack Exchange Inc., *Survey 2026 Public CSV & Schema* — [https://github.com/StackExchange/Survey/tree/main/packages/archive/2026](https://github.com/StackExchange/Survey/tree/main/packages/archive/2026) *(Licensed under [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/) and [DbCL 1.0](https://opendatacommons.org/licenses/dbcl/1-0/))*
- **Project Repository, Notebooks & FastAPI Service:** Fernando Shigeru Wakabayashi, *Stack Overflow 2026 Developer Survey Analysis* — [https://github.com/shigerufw/stackoverflow_survey](https://github.com/shigerufw/stackoverflow_survey)
- **CRISP-DM Methodology:** Chapman, P. et al. (2000), *CRISP-DM 1.0: Step-by-step data mining guide*
- **LightGBM:** Ke, G. et al. (2017), *LightGBM: A Highly Efficient Gradient Boosting Decision Tree*, NeurIPS
- **Model Interpretability:** scikit-learn Documentation — [Permutation Feature Importance](https://scikit-learn.org/stable/modules/permutation_importance.html) and [Partial Dependence Plots](https://scikit-learn.org/stable/modules/partial_dependence.html)
- **API Serving:** Tiangolo, *FastAPI Documentation* — [https://fastapi.tiangolo.com](https://fastapi.tiangolo.com)
