# Employee Attrition Prediction — HR Employee Attrition Dataset
## Complete Report
**Notebook:** `employee-attrition-95.ipynb` (40 code cells, 0 markdown cells, executed end-to-end, no errors)
**Date of this report:** 2 December 2026
**Seed used everywhere:** 42 (train/test split; the baseline set no seed, so its
split changed on every run — seed 42 was fixed here so the split is the same on every run.
TruncatedSVD uses seed 12, exactly as in the baseline.)
**What changed in this rebuild:** training and results follow the checked
baseline — same ColumnTransformer preprocessing, same TruncatedSVD with
3 components, same six models, same 70/30 split. Only the variable names
were renamed consistently throughout the notebook, and 30 EDA cells
(EDA 1–30) were added. No new models were added and nothing in the training
pipeline was changed. One reporting difference: the baseline's score table
used **training** accuracy, so this run reports **test** accuracy instead —
see Section 5.
**No-markdown rebuild (user rule):** the notebook is 40 code cells only
(0 markdown cells), each EDA code cell starting with a short `print("EDA N")`
line. It was executed end-to-end and the verified numbers are in Section 5.
---
## 1. Dataset and model
| Item | Detail |
|---|---|
| Dataset used | HR Employee Attrition — 1,470 employees, 35 columns |
| Target | `Attrition`: **Yes = left the company (237, 16.12%)**, No = stayed (1,233, 83.88%) |
| Models | Bagging, KNN, Random Forest, AdaBoost, Gradient Boosting, MLP — each run through the same pipeline: ColumnTransformer preprocessing + TruncatedSVD (3 components) + classifier |
| Split | 70/30, seed 42 → train 1,029, test 441 |
---
## 2. Dataset
| Item | Detail |
|---|---|
| Dataset | HR Employee Attrition (IBM HR Analytics employee attrition data), file `HR-Employee-Attrition.csv` |
| Local copy in this repo | `data/HR-Employee-Attrition.csv` (1,470 rows, 228 KB) |
| Rows | **1,470** |
| Columns | **35** — 26 numeric/integer + 9 categorical, target `Attrition` |
| Target | `Attrition`: **No = stayed (1,233, 83.88%)**, **Yes = left (237, 16.12%)** — imbalanced, about 1 leaver in 6 |
| Duplicated rows | 0 |
| Literal missing values (NaN) | **0 in every column** |
| Train / test split | 70/30, seed 42 → train **1,029**, test **441** (test: 61 leavers, 380 stayers) |
### Features (34)
Demographics: Age, Gender, MaritalStatus, Education, EducationField,
DistanceFromHome, NumCompaniesWorked.
Job: Department, JobRole, JobLevel, JobSatisfaction, JobInvolvement,
BusinessTravel, OverTime, PerformanceRating, TrainingTimesLastYear,
YearsAtCompany, YearsInCurrentRole, YearsSinceLastPromotion,
YearsWithCurrManager, TotalWorkingYears.
Pay: DailyRate, HourlyRate, MonthlyIncome, MonthlyRate, PercentSalaryHike,
StockOptionLevel.
Satisfaction: EnvironmentSatisfaction, RelationshipSatisfaction,
WorkLifeBalance.
Identifiers/constants: EmployeeCount (always 1), EmployeeNumber (row id),
Over18 (always Y), StandardHours (always 80) — kept in the data exactly as
the baseline keeps them; they carry no signal.
Descriptive statistics (full table: `outputs/tables/dataset_summary.csv`):
| Column | Mean | Std | Min | Median | Max |
|---|---|---|---|---|---|
| Age | 36.92 | 9.14 | 18 | 36 | 60 |
| DailyRate | 802.49 | 403.51 | 102 | 802 | 1,499 |
| DistanceFromHome | 9.19 | 8.11 | 1 | 7 | 29 |
| MonthlyIncome | 6,502.93 | 4,707.96 | 1,009 | 4,919 | 19,999 |
| MonthlyRate | 14,313.10 | 7,117.79 | 2,094 | 14,283 | 26,999 |
| PercentSalaryHike | 15.21 | 3.66 | 11 | 14 | 25 |
| TotalWorkingYears | 11.28 | 7.78 | 0 | 10 | 40 |
| YearsAtCompany | 7.01 | 6.13 | 0 | 6 | 40 |
| YearsInCurrentRole | 4.23 | 3.62 | 0 | 3 | 18 |
| YearsSinceLastPromotion | 2.19 | 3.22 | 0 | 1 | 15 |
| YearsWithCurrManager | 4.12 | 3.57 | 0 | 3 | 17 |
---
## 3. EDA summary — 30 cells
The notebook contains **exactly 30 EDA code cells**, each as a code cell only
(no markdown heading — the notebook has 0 markdown cells). Each EDA code cell
starts with a short `print("EDA N")` line so the numbering is visible from the
code alone. Every cell produces a real output (table or chart). All EDA
cells work on a copy of the data (`hr_df`), so they cannot change the training
data or the results.
| # | EDA cell | What it shows | Key finding |
|---|---|---|---|
| 1 | Dataset shape, columns and data types | Shape, columns, dtypes | 1,470 rows × 35 columns; 26 numeric, 9 categorical |
| 2 | First 10 rows | `head(10)` | Real employee records; no obvious data-entry errors |
| 3 | Last 10 rows | `tail(5)` | Nothing unusual at the end of the file |
| 4 | Descriptive statistics | `describe()` | Mean Age ≈ 37, mean MonthlyIncome ≈ 6,503, mean YearsAtCompany ≈ 7 |
| 5 | Target balance | Counts, % and bar chart | No 1,233 (83.9%) vs Yes 237 (16.1%) — imbalanced |
| 6 | Missing values | Literal NaNs per column | 0 missing values in every column |
| 7 | Duplicates and unique values | Duplicates, unique counts | 0 duplicates; 4 constant columns (EmployeeCount, Over18, StandardHours + EmployeeNumber as id) |
| 8 | Histograms of numeric features | 9 histograms | MonthlyIncome and TotalWorkingYears are right-skewed; Age roughly bell-shaped |
| 9 | Boxplots and outliers (IQR rule) | IQR outlier counts + 9 boxplots | Outliers kept — they are real values (e.g. MonthlyIncome up to 19,999) |
| 10 | Correlation matrix (numbers) | Full correlation table | Strongest links are YearsAtCompany–YearsInCurrentRole–YearsWithCurrManager (tenure block) |
| 11 | Correlation of every feature with Attrition, ranked | Ranked table + bar chart | OverTime +0.246, MaritalStatus +0.162; TotalWorkingYears −0.171, JobLevel −0.169, MonthlyIncome −0.160 |
| 12 | Age distribution by Attrition | KDE by Attrition | Leavers are younger (mean 33.6 vs 37.6) |
| 13 | MonthlyIncome distribution by Attrition | KDE by Attrition | Leavers earn less (mean 4,787 vs 6,833) |
| 14 | YearsAtCompany distribution by Attrition | KDE by Attrition | Leavers have shorter tenure (mean 5.1 vs 7.4 years) |
| 15 | JobRole counts | Counts + bar chart | Largest roles: Sales Executive 326, Research Scientist 292, Laboratory Technician 259 |
| 16 | Attrition rate by Department | Rate table + chart | Sales 0.206 (n=446), Human Resources 0.190 (n=63), R&D 0.138 (n=961) |
| 17 | Attrition rate by OverTime | Rate table + chart | OverTime Yes 0.305 (n=416) vs No 0.104 (n=1,054) — the strongest single split |
| 18 | Attrition rate by Gender | Rate table + chart | Male 0.170 (n=882) vs Female 0.148 (n=588) — small gap |
| 19 | Attrition rate by MaritalStatus | Rate table + chart | Single 0.255 (n=470) vs Married 0.125 (n=673) vs Divorced 0.101 (n=327) |
| 20 | Attrition rate by JobSatisfaction | Rate table + chart | Rating 1: 0.228 (n=289); rating 4: 0.113 (n=459) |
| 21 | Attrition rate by WorkLifeBalance | Rate table + chart | Rating 1: 0.313 (n=80, small); rating 3: 0.142 (n=893) |
| 22 | Attrition rate by BusinessTravel | Rate table + chart | Travel Frequently 0.249 (n=277) vs Rarely 0.150 vs Non-Travel 0.080 (n=150) |
| 23 | Attrition rate by EducationField | Rate table + chart | Human Resources 0.259 (n=27, tiny); Technical Degree 0.242 (n=132); Life Sciences 0.147 (n=606) |
| 24 | Attrition rate by EnvironmentSatisfaction | Rate table + chart | Rating 1: 0.254 (n=284); ratings 2–4: 0.135–0.150 |
| 25 | Attrition rate by JobInvolvement | Rate table + chart | Rating 1: 0.337 (n=83, small); rating 4: 0.090 (n=144) |
| 26 | Attrition rate by PerformanceRating | Rate table + chart | Rating 3: 0.161 (n=1,244) vs rating 4: 0.164 (n=226) — no gap |
| 27 | Attrition rate by StockOptionLevel | Rate table + chart | Level 0: 0.244 (n=631); level 1: 0.094 (n=596); level 2: 0.076 (n=158) |
| 28 | Attrition rate by age band | Bands + rate table and chart | 18–25: 0.348 (n=115); 26–35: 0.191 (n=606); 36–45: 0.092 (n=468) — youngest leave most |
| 29 | Attrition rate by income band | Bands + rate table and chart | <3,000: 0.286 (n=395); 5,000–8,000: 0.100 (n=340); 12,000+: 0.056 (n=195) |
| 30 | Attrition rate by years-at-company band | Bands + rate table and chart | 0–2 years: 0.289 (n=298); 11–20 years: 0.067 (n=180) — newest leave most |
**Main EDA conclusions:** attrition is concentrated in the same places every
cut points to — overtime (0.305 vs 0.104), short tenure (0–2 years: 0.289),
young age (18–25: 0.348), low income (<3,000: 0.286), single status (0.255)
and low job involvement (rating 1: 0.337). No single feature separates
leavers from stayers — the strongest correlation with Attrition is only
+0.246 (OverTime) — which is why the models top out near the majority-class
rate (Section 5).
---
## 4. Models
| Step | Settings (exactly as in the baseline) |
|---|---|
| Train / test split | 70/30, `random_state=42` (fixed here; the baseline set no seed) → train 1,029, test 441 |
| Numeric preprocessing | `SimpleImputer(strategy="median")` + `StandardScaler(with_mean=True)` |
| Categorical preprocessing | `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder()` + `StandardScaler(with_mean=False)` |
| Dimensionality reduction | `TruncatedSVD(n_components=3, random_state=12)` — applied to the processed features before every model |
| Models | `BaggingClassifier()` (defaults), `KNeighborsClassifier()` (defaults), `RandomForestClassifier()` (defaults), `AdaBoostClassifier()` (defaults), `GradientBoostingClassifier()` (defaults), `MLPClassifier()` (defaults) |
| Preprocessing | No manual feature selection; all 34 features go into the pipeline |
The 3-component SVD is the main bottleneck: it compresses the processed
features (dozens of one-hot columns) down to 3 numbers before any model sees
them, which throws away most of the signal the EDA found (Section 8).
---
## 5. Results accuracy
"Verified" column is what this project measured by running the code
(test set n=441, seed 42). **The 95% figure in the title does not hold on
the test set.** The baseline's score table used training accuracy — Random
Forest scores 1.0000 and Bagging 0.9806 on the training set, but 0.8594 and
0.8322 on the test set. Test accuracy is the honest number and is what is
reported here.
| Model | Train accuracy | Verified test accuracy |
|---|---|---|
| Gradient Boosting | 0.9038 | **0.8639 (381/441)** |
| Random Forest | 1.0000 | 0.8594 (379/441) |
| MLP | 0.8484 | 0.8549 (377/441) |
| AdaBoost | 0.8523 | 0.8526 (376/441) |
| KNN | 0.8630 | 0.8458 (373/441) |
| Bagging | 0.9806 | 0.8322 (367/441) |
| Majority-class baseline (always predict "No") | — | 0.8617 (380/441) |
Full table: `outputs/tables/model_comparison.csv`.
The best model beats the majority-class baseline by **0.0022** — two test
rows. Accuracy is the wrong headline for this data: with only 16% leavers,
a model that predicts "nobody leaves" already scores 0.8617. The useful
numbers are the per-class ones below.
Per-class results, Gradient Boosting (test set, n=441):
| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| No = stayed | 0.8846 | 0.9684 | 0.9246 | 380 |
| Yes = left | 0.5200 | 0.2131 | 0.3023 | 61 |
Full table: `outputs/tables/classification_report.csv`.
The model finds only 13 of the 61 leavers (recall 0.2131) and misses 48.
Its ROC-AUC is 0.6853 — better than chance (0.5) but weak. MLP has the best
ROC-AUC (0.7018) despite lower accuracy. No model is good at spotting
leavers; they mostly learn "predict No".
---
## 6. Model validation
### 6.1 5-fold cross-validation (training data, stratified, seed 42)
Full table: `outputs/tables/cv_table.csv`.
| Model | CV accuracy mean | CV accuracy std | Fold scores |
|---|---|---|---|
| MLP | 0.8465 | 0.0152 | 0.8641, 0.8204, 0.8398, 0.8544, 0.8537 |
| AdaBoost | 0.8377 | 0.0065 | 0.8447, 0.8398, 0.8252, 0.8398, 0.8390 |
| Random Forest | 0.8319 | 0.0124 | 0.8398, 0.8252, 0.8107, 0.8398, 0.8439 |
| KNN | 0.8319 | 0.0148 | 0.8447, 0.8398, 0.8058, 0.8252, 0.8439 |
| Gradient Boosting | 0.8309 | 0.0105 | 0.8447, 0.8155, 0.8301, 0.8398, 0.8244 |
| Bagging | 0.8241 | 0.0056 | 0.8301, 0.8204, 0.8155, 0.8301, 0.8244 |
CV agrees with the test set: all six models sit between 0.824 and 0.847, and
the differences between them are within noise. No model stands out.
### 6.2 Confusion matrix (Gradient Boosting, test set, n=441; rows = true, columns = predicted)
| | Predicted No | Predicted Yes |
|---|---|---|
| **True No (stayed)** | **368** | 12 |
| **True Yes (left)** | 48 | **13** |
Chart: `outputs/figures/confusion_matrix.png`.
48 of 61 leavers are predicted as stayers. Only 25 employees are flagged as
leavers at all, and 12 of those 25 are false alarms.
### 6.3 ROC-AUC (test set)
| Model | ROC-AUC |
|---|---|
| MLP | **0.7018** |
| Random Forest | 0.6874 |
| Bagging | 0.6872 |
| Gradient Boosting | 0.6853 |
| AdaBoost | 0.6615 |
| KNN | 0.6237 |
Chart: `outputs/figures/roc_curves.png`. All six curves sit modestly above
the diagonal; none is strong.
### 6.4 Classification report (Gradient Boosting, test set)
Full table: `outputs/tables/classification_report.csv` (see Section 5 for
the per-class numbers). Macro-average precision/recall/F1 are 0.7023 /
0.5908 / 0.6135; weighted average is 0.8342 / 0.8639 / 0.8385.
### 6.5 Learning curve (Gradient Boosting, accuracy, 3-fold)
Full table: `outputs/tables/learning_curve.csv`.
Chart: `outputs/figures/learning_curve.png`.
| Training examples | Training accuracy | Validation accuracy |
|---|---|---|
| 68 | 1.0000 | 0.8086 |
| 222 | 0.9940 | 0.8280 |
| 377 | 0.9655 | 0.8299 |
| 531 | 0.9385 | 0.8154 |
| 686 | 0.9257 | 0.8290 |
Training accuracy falls from 1.00 to 0.93 as data is added while validation
accuracy stays flat around 0.82–0.83 — the model memorises small training
sets and more data of the same kind does not help. The bottleneck is the
3-component SVD and the weak signal, not the amount of data.
---
## 7. Graphs and tables
All files are generated by running the notebook. Figures are PNG (150 dpi);
tables are CSV.
### Figures — `outputs/figures/` (28 files)
| File | Content |
|---|---|
| `eda05_target_balance.png` | Attrition bar chart (1,233 No vs 237 Yes) |
| `eda08_histograms.png` | Histograms of 9 numeric features |
| `eda09_boxplots.png` | Boxplots of 9 numeric features |
| `eda10_correlation_heatmap.png` | Correlation heatmap (numeric features) |
| `eda11_feature_attrition_corr.png` | Ranked correlation of each feature with Attrition |
| `eda12_age_by_attrition.png` | Age distribution by Attrition (KDE) |
| `eda13_income_by_attrition.png` | MonthlyIncome distribution by Attrition (KDE) |
| `eda14_years_by_attrition.png` | YearsAtCompany distribution by Attrition (KDE) |
| `eda15_jobrole_counts.png` | Employees per JobRole |
| `eda16_department_attrition.png` | Attrition rate by Department |
| `eda17_overtime_attrition.png` | Attrition rate by OverTime |
| `eda18_gender_attrition.png` | Attrition rate by Gender |
| `eda19_marital_attrition.png` | Attrition rate by MaritalStatus |
| `eda20_jobsat_attrition.png` | Attrition rate by JobSatisfaction |
| `eda21_wlb_attrition.png` | Attrition rate by WorkLifeBalance |
| `eda22_travel_attrition.png` | Attrition rate by BusinessTravel |
| `eda23_edufield_attrition.png` | Attrition rate by EducationField |
| `eda24_envsat_attrition.png` | Attrition rate by EnvironmentSatisfaction |
| `eda25_jobinv_attrition.png` | Attrition rate by JobInvolvement |
| `eda26_perfrating_attrition.png` | Attrition rate by PerformanceRating |
| `eda27_stockopt_attrition.png` | Attrition rate by StockOptionLevel |
| `eda28_age_bands.png` | Attrition rate by age band |
| `eda29_income_bands.png` | Attrition rate by income band |
| `eda30_years_bands.png` | Attrition rate by years-at-company band |
| `confusion_matrix.png` | Confusion matrix, Gradient Boosting (test set, n=441) |
| `roc_curves.png` | ROC curves, all six models (test set) |
| `model_comparison.png` | Model comparison (test accuracy) |
| `learning_curve.png` | Learning curve, Gradient Boosting (accuracy) |
### Tables — `outputs/tables/` (28 files)
| File | Content |
|---|---|
| `dataset_summary.csv` | Descriptive statistics (`describe()`) |
| `target_distribution.csv` | Attrition counts and percentages |
| `missing_counts.csv` | Literal NaNs per column |
| `unique_counts.csv` | Unique values per column |
| `outliers_iqr.csv` | IQR outlier counts per numeric feature |
| `correlation_matrix.csv` | Full correlation matrix (numeric features) |
| `feature_attrition_corr.csv` | Ranked correlation of each feature with Attrition |
| `jobrole_counts.csv` | Employees per JobRole |
| `dept_attrition.csv` | Attrition rate by Department |
| `overtime_attrition.csv` | Attrition rate by OverTime |
| `gender_attrition.csv` | Attrition rate by Gender |
| `marital_attrition.csv` | Attrition rate by MaritalStatus |
| `jobsat_attrition.csv` | Attrition rate by JobSatisfaction |
| `wlb_attrition.csv` | Attrition rate by WorkLifeBalance |
| `travel_attrition.csv` | Attrition rate by BusinessTravel |
| `edufield_attrition.csv` | Attrition rate by EducationField |
| `envsat_attrition.csv` | Attrition rate by EnvironmentSatisfaction |
| `jobinv_attrition.csv` | Attrition rate by JobInvolvement |
| `perfrating_attrition.csv` | Attrition rate by PerformanceRating |
| `stockopt_attrition.csv` | Attrition rate by StockOptionLevel |
| `age_bands.csv` | Attrition rate by age band |
| `income_bands.csv` | Attrition rate by income band |
| `years_bands.csv` | Attrition rate by years-at-company band |
| `model_comparison.csv` | Train/test accuracy, precision, recall, F1, ROC-AUC — all six models |
| `cv_table.csv` | 5-fold CV accuracy per fold (training data) |
| `classification_report.csv` | Precision, recall, F1 per class (Gradient Boosting) |
| `learning_curve.csv` | Training / validation accuracy by training-set size |
| `eda01_dtypes.csv` | Column names and data types |
### Other files in this folder
| File | Content |
|---|---|
| `employee-attrition-95.ipynb` | **The new notebook** — 40 code cells, 0 markdown cells, executed, no errors |
| `data/HR-Employee-Attrition.csv` | The dataset (1,470 rows) |
| `REPORT.md` | This report |
| `README.md` | Short README with how to run and the results table |
---
## 8. Limitations
1. **The 95% title figure is a training accuracy, not a test result.**
   The baseline's score table used `model.score(X_train, y_train)` — Random
   Forest 1.0000 and Bagging 0.9806 on train. On the held-out test set the
   best model scores 0.8639, barely above the 0.8617 majority-class baseline.
2. **TruncatedSVD with 3 components throws away most of the signal.**
   All processed features are compressed to 3 numbers before any model sees
   them. The EDA shows the signal is spread across overtime, tenure, age,
   income and satisfaction — 3 components cannot carry it. A run without the
   SVD step (or with more components) would be the first thing to try.
3. **The model barely finds leavers.** Recall for Yes is 0.2131 — 48 of 61
   leavers are missed. Accuracy looks fine only because leavers are 16% of
   the data. Precision/recall/F1 for the Yes class are the numbers that
   matter here, not accuracy.
4. **Small, single-company dataset.** 1,470 employees from one (anonymised)
   company. Results do not generalise to other companies, industries, or
   time periods without external validation.
5. **No seed in the baseline split.** The baseline's 70/30 split had no
   random state, so its exact test set changed on every run. This run fixes
   seed 42; a different seed moves the numbers by a few points.
6. **Constant and id columns kept.** EmployeeCount, Over18 and StandardHours
   are constant and EmployeeNumber is a row id; the baseline keeps them and
   so does this run. They add noise, not signal.
7. **No threshold tuning, no class weighting, no calibration.** The 0.5
   decision threshold was not tuned, no class weights were used despite the
   84/16 imbalance, and no separate test population was used to check the
   model.
8. **Not a hiring or HR decision tool.** This is a learning / portfolio
   notebook. It must not be used to make employment decisions about real
   people.
---
## 9. How to run
```bash
# 1. Go to this folder
cd 40-employee-attrition-95
# 2. Use the project Python environment (pandas, matplotlib, seaborn, scikit-learn, nbconvert)
~/workspace/venv_nb/bin/python -m nbconvert --to notebook --execute \
employee-attrition-95.ipynb \
--output employee-attrition-95.ipynb \
--ExecutePreprocessor.timeout=1200
```
The notebook reads `data/HR-Employee-Attrition.csv` (shipped in this folder).
Running it regenerates all files under `outputs/figures/` and
`outputs/tables/`. Runtime is a few minutes.
---
