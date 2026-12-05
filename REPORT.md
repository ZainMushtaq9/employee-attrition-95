# Employee Attrition Prediction: 87.98% Accuracy, 42% of Leavers Caught

## 1. Title

Employee Attrition Prediction: 87.98% Accuracy, 42% of Leavers Caught

## 2. Abstract

This project predicts whether an employee leaves, on 1,470 HR records with 34 features (age, role, income, satisfaction scores, tenure and more). Only 237 employees (16.12%) left, so the majority baseline is already 0.8388. Six models are trained on a stratified 70/30 split (1,029 train / 441 test).

Logistic Regression is best: test accuracy **0.8798**, macro precision 0.8058, macro recall 0.6951, macro F1 0.7310, ROC-AUC 0.8227, with 5-fold cross-validation accuracy **0.8824**. MLP reaches 0.8526, AdaBoost 0.8481, KNN and Gradient Boosting 0.8435 each, Random Forest 0.8413. The simple linear model beats every non-linear one — and still the ceiling is low: leaver recall is only 0.4225, so of 71 leavers in the test set the best model catches 30 and misses 41. The final three-sample demo scores 2/3. The data file is not shipped in the repository.

## 3. Gap

Attrition prediction is usually reported as a comfortable accuracy in the high 80s, and 0.8798 looks like that kind of result until it is read against the base rate. The majority baseline — predict "stayed" for everyone — already scores 0.8390 on this test set, so the best model's real gain over guessing is 4.08 points. And the class that matters, the leavers, is where the model is weakest: it catches 30 of 71.

What was missing was a report that separates the easy part from the hard part: per-class recall, the caught/missed counts in plain numbers, and the tenure-band attrition rates that show where leaving actually happens. The data also sets a visible ceiling — the strongest single correlation with attrition is TotalWorkingYears at −0.171, and no feature clears 0.18 — so the gap is in the data as much as in the models, and the report says so instead of tuning the number upward.

## 4. Innovation

The innovation is the honest-ceiling framing, applied to a deliberately broad comparison:

- **The linear model wins and is reported as the winner.** Logistic Regression (0.8798) beats MLP (0.8526), AdaBoost (0.8481) and all three tree models. There is no pressure in this notebook to make the complex model win; the table is printed in test-accuracy order and the simple model sits on top.
- **Leaver recall is the headline metric alongside accuracy.** Every model is judged on macro recall and F1, and the best model's per-class table is shown in full: leaver precision 0.7143, leaver recall 0.4225, leaver F1 0.5310. The 41 missed leavers are counted, not averaged away.
- **Attrition is located, not just predicted.** Attrition rate by years at the company falls from 0.2886 in the first two years to 0.0813 after ten; Sales Representatives leave at 0.3976 against 0.0250 for Research Directors; overtime workers leave at 0.3053 against 0.1044 for the rest. The model learns what the bands already show, and the bands are printed so the reader can see it.
- **Constant columns removed, not modelled.** Four columns (EmployeeCount, EmployeeNumber, Over18, StandardHours) are constant across all 1,470 rows and are dropped before modelling instead of being left in as noise.

## 5. Methodology

1. **Load** `HR-Employee-Attrition.csv` (1,470 rows × 35 columns): Age, Attrition (target), BusinessTravel, DailyRate, Department, DistanceFromHome, Education, EducationField, EmployeeCount, EmployeeNumber, EnvironmentSatisfaction, Gender, HourlyRate, JobInvolvement, JobLevel, JobRole, JobSatisfaction, MaritalStatus, MonthlyIncome, MonthlyRate, NumCompaniesWorked, Over18, OverTime, PercentSalaryHike, PerformanceRating, RelationshipSatisfaction, StandardHours, StockOptionLevel, TotalWorkingYears, TrainingTimesLastYear, WorkLifeBalance, YearsAtCompany, YearsInCurrentRole, YearsSinceLastPromotion, YearsWithCurrManager.
2. **Explore**: dtypes, missing values (0 in every column), exact duplicates (0), descriptive statistics, target balance (No 1,233 / 83.88%, Yes 237 / 16.12%), attrition rates by Department, OverTime, JobRole, Gender, MaritalStatus, BusinessTravel, JobSatisfaction, WorkLifeBalance and EnvironmentSatisfaction, and correlations with attrition.
3. **Clean**: drop the four constant columns (EmployeeCount, EmployeeNumber, Over18, StandardHours). Rows before cleaning 1,470, after cleaning 1,470; missing values after cleaning 0; exact duplicates after cleaning 0; target after cleaning No 1,233, Yes 237.
4. **Split**: stratified 70/30 split, `random_state=42`: train 1,029 rows, test 441 rows; target rate 0.1613 in train, 0.1610 in test.
5. **Preprocess**: 23 numeric columns with median imputation and standard scaling; 7 categorical columns (BusinessTravel, Department, EducationField, Gender, JobRole, MaritalStatus, OverTime) with most-frequent imputation and one-hot encoding (`handle_unknown="ignore"`). All preprocessing is fitted on train only, inside each pipeline.
6. **Train** six models, all `random_state=42`: Logistic Regression (max_iter 1,000); KNN (k=5, with scaling); Random Forest (100 trees); AdaBoost; Gradient Boosting; MLP (with scaling).
7. **Validate** with 5-fold stratified cross-validation for the best model (Logistic Regression): folds 0.8932, 0.8981, 0.8447, 0.9029, 0.8732; mean 0.8824, std 0.0214.
8. **Evaluate** on the 441 held-out test rows: accuracy, macro precision, recall, F1 and ROC-AUC per model, classification report and confusion matrix for the best model, Random Forest feature importance (top 15), train-vs-test accuracy gap for the best model, majority-class dummy baseline, leavers caught/missed counts, and attrition rate by years-at-company band. All metrics are saved to `results_summary.csv`.

## 6. Dataset

HR records for 1,470 employees of a single company, with a binary attrition flag. The file is **not** shipped in the repository; the notebook loads the local file `HR-Employee-Attrition.csv` placed beside it.

| Item | Value |
|---|---|
| File | `HR-Employee-Attrition.csv` (1,470 rows × 35 columns) |
| Target | Attrition (No / Yes) |
| Stayed | 1,233 (83.88%) |
| Left | 237 (16.12%) |
| Features after cleaning | 30 (23 numeric, 7 categorical) |
| Constant columns dropped | EmployeeCount, EmployeeNumber, Over18, StandardHours |
| Missing values | 0 |
| Exact duplicate rows | 0 |
| Rows after cleaning | 1,470 |
| Majority-class baseline accuracy | 0.8388 |
| Train / test rows | 1,029 / 441 (leavers 71 in test) |

Leaving concentrates in the young, the new and the overworked. Years at the company: 0–2 years 0.2886 (298 employees), 2–5 years 0.1382, 5–10 years 0.1228, over 10 years 0.0813. Job role: Sales Representative 0.3976, Laboratory Technician 0.2394, Human Resources 0.2308, Research Director 0.0250, Manager 0.0490. Overtime: Yes 0.3053, No 0.1044. Marital status: Single 0.2553, Married 0.1248, Divorced 0.1009. Leavers average 33.61 years old and 4,787.09 monthly income against 37.56 years and 6,832.74 for stayers; 5.13 years at the company against 7.37; 8.24 total working years against 11.86. Strongest correlations with attrition are all weak: TotalWorkingYears −0.171, JobLevel −0.169, YearsInCurrentRole −0.161, MonthlyIncome −0.160, Age −0.159, YearsWithCurrManager −0.156.

![Attrition rate by years-at-company band](figures/attrition-rate-by-years-band.png)

## 7. Results

All numbers below come from the executed notebook outputs and `results_summary.csv`. Nothing is estimated or rounded beyond the decimals shown.

### Model comparison (test set, n = 441)

| Model | Test accuracy | Precision (macro) | Recall (macro) | F1 (macro) | ROC-AUC | CV accuracy (5-fold) |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.8798 | 0.8058 | 0.6951 | 0.7310 | 0.8227 | 0.8824 |
| MLP | 0.8526 | 0.7250 | 0.6675 | 0.6887 | 0.7517 | — |
| AdaBoost | 0.8481 | 0.7143 | 0.6249 | 0.6493 | 0.7879 | — |
| KNN k=5 | 0.8435 | 0.7057 | 0.5596 | 0.5689 | 0.6877 | — |
| Gradient Boosting | 0.8435 | 0.6996 | 0.5994 | 0.6208 | 0.7995 | — |
| Random Forest | 0.8413 | 0.6905 | 0.5640 | 0.5753 | 0.7702 | — |

Best model by test accuracy: **Logistic Regression (0.8798)**. Every other model sits within 0.841–0.853, so the ranking below the winner is nearly flat — the models agree with each other more than they differ. The majority-class dummy scores 0.8390, so the best model adds 4.08 points over guessing "stayed" for everyone, and Random Forest adds only 0.23 points.

![Test accuracy by model](figures/model-comparison.png)

### Classification report — Logistic Regression, test set (n = 441)

| Class | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| stayed (0) | 0.8972 | 0.9676 | 0.9311 | 370 |
| left (1) | 0.7143 | 0.4225 | 0.5310 | 71 |
| **Accuracy** | | | **0.8798** | **441** |
| Macro avg | 0.8058 | 0.6951 | 0.7310 | 441 |
| Weighted avg | 0.8678 | 0.8798 | 0.8667 | 441 |

Confusion matrix (rows true, columns predicted): stayers correctly identified 358, stayers misflagged 12; leavers missed 41, leavers caught 30. In operational terms: **71 leavers in test, 30 caught, 41 missed.** The model is good at recognising stayers (recall 0.9676) and poor at recognising leavers (recall 0.4225) — the class the business cares about. Test set size 441, correct 388.

![Confusion matrix, Logistic Regression](figures/confusion-matrix.png)

### Feature importance (Random Forest, top 15)

| Feature | Importance |
|---|---|
| MonthlyIncome | 0.0764 |
| Age | 0.0602 |
| TotalWorkingYears | 0.0595 |
| DailyRate | 0.0498 |
| MonthlyRate | 0.0464 |
| HourlyRate | 0.0444 |
| YearsAtCompany | 0.0409 |
| DistanceFromHome | 0.0391 |
| NumCompaniesWorked | 0.0375 |
| YearsWithCurrManager | 0.0370 |
| PercentSalaryHike | 0.0306 |
| StockOptionLevel | 0.0287 |
| OverTime_Yes | 0.0283 |
| OverTime_No | 0.0274 |
| EnvironmentSatisfaction | 0.0271 |

Importance is spread thinly — the top feature holds only 0.0764 — which matches the weak correlations in Section 6. No single feature drives attrition; the signal is diffuse across income, age, tenure and pay-rate variables. Notably, OverTime (overtime rate 0.3053 vs 0.1044) ranks only 13th–14th in importance, behind pay-rate variables that correlate less strongly.

![Random Forest top 15 feature importances](figures/feature-importance.png)

## 8. Validation

- **Cross-validation:** 5-fold stratified CV for Logistic Regression only: folds 0.8932, 0.8981, 0.8447, 0.9029, 0.8732; mean 0.8824, std 0.0214; test 0.8798. CV and test agree within 0.003, so the test score is not a lucky split. MLP, AdaBoost, KNN, Gradient Boosting and Random Forest have no CV scores.
- **Train/test gap:** Logistic Regression train accuracy (sample) 0.897, test 0.8798, gap 0.0172. The notebook's verdict is "fit looks balanced".
- **Overfit / underfit verdict:** neither. The gap is 0.0172, CV matches test, and the model is not memorising — it is hitting the ceiling of what these features contain. The six models' test accuracies span only 0.8413–0.8798, which is the signature of a data ceiling rather than a modelling failure: changing the algorithm barely moves the number.
- **Honest reading of 0.8798:** the score is real under the stated protocol, and its limits are the leaver recall of 0.4225 and the weak features. No feature correlates with attrition above 0.18 in magnitude, the test set holds only 71 leavers, and the best model beats the dummy by 4.08 points. The model is useful as a ranking tool for retention conversations and weak as a leaver detector; 41 of 71 test leavers slip through.
- **Data quality:** 0 missing values, 0 exact duplicate rows; cleaning removed 0 rows and 4 constant columns.

## 9. Final prediction demo

The last notebook cell runs the best model (Logistic Regression, test accuracy 0.8798) live on the first three held-out test employees, taken in order, with the true label next to each prediction:

| Row | Predicted | True | Verdict |
|---|---|---|---|
| 1 | 1 (left) | 0 (stayed) | WRONG |
| 2 | 0 (stayed) | 0 (stayed) | CORRECT |
| 3 | 0 (stayed) | 0 (stayed) | CORRECT |

**Correct: 2 / 3.** The one miss is a false alarm — a stayer the model flagged as a leaver.

## 10. Future plan

1. **Cross-validate all models:** only Logistic Regression has CV scores; run 5-fold CV for the other five so the ranking rests on repeated folds, especially since the top six span only 3.85 points.
2. **Optimise for leaver recall, not accuracy:** tune the decision threshold and class weights for recall at a fixed false-alarm budget — catching 30 of 71 leavers is the number to move, and accuracy will not move it.
3. **Get behavioural features:** the current file has HR facts and satisfaction scores. Engagement signals (recent manager change, skipped promotion, falling performance, unanswered leave requests) are the early-warning signals this file lacks, and they are the most likely route past the 0.88 ceiling.
4. **Survival framing:** model time-to-leaving instead of a binary flag, so the 0–2-year band (28.86% attrition) can be targeted with onboarding and early-career retention in the first months.
5. **Test the overtime lever directly:** overtime workers leave at 0.3053 against 0.1044. Check whether overtime hours, not just the overtime flag, predict leaving, and whether capping overtime changes retention.
6. **Calibrate the probabilities:** report calibrated attrition probabilities with a reliability check before any score is used to prioritise retention conversations.

## 11. References

- HR employee attrition records — `HR-Employee-Attrition.csv`, 1,470 rows: demographic, role, pay, satisfaction and tenure columns. The file is **not** shipped in the repository; the notebook loads the local file. (Data provenance; no external notebook or author is referenced here.)
- Scikit-learn — LogisticRegression, KNeighborsClassifier, RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier, MLPClassifier, StratifiedKFold cross-validation, classification metrics.
- NumPy / pandas / Matplotlib / Seaborn — numerical work, data handling and figures.

## 12. Reproducibility

- **Notebook:** `40-employee-attrition-95-github.ipynb` — 34 code cells, all executed with stored outputs (execution counts 1–34, 0 errors). Run top to bottom; it regenerates `results_summary.csv` from the HR CSV file.
- **Files needed in the same folder:** `HR-Employee-Attrition.csv` (1,470 rows, 35 columns). The notebook loads a local file only — no download step and no external data path. The data file is not shipped in the repository; place it beside the notebook before running.
- **Environment:** Python 3.12 with NumPy, pandas, Matplotlib, Seaborn and scikit-learn. Random seeds are fixed (`random_state=42`) for the split, the forest, AdaBoost, Gradient Boosting, MLP and the cross-validation folds, so a rerun gives the same numbers.
- **Split rule (exact):** stratified 70/30 split, `random_state=42`; train 1,029 rows, test 441 rows. Before the split, drop the constant columns EmployeeCount, EmployeeNumber, Over18 and StandardHours; rows after cleaning 1,470.
- **Expected outputs:** Logistic Regression test accuracy 0.8798 with CV 0.8824; MLP test 0.8526; leavers caught 30 of 71; final demo 2/3 CORRECT.
- **Figures:** the notebook was executed with the Matplotlib Agg backend, so its `plt.show()` calls stored no image outputs. The four figures in `figures/` were therefore plotted afterwards from the notebook's stored numeric outputs and `results_summary.csv` (test accuracy by model from the six test scores; confusion matrix from the stored [[358, 12], [41, 30]]; feature importances from the stored Random Forest values; attrition rate by years-at-company band from the stored band values). No number in any figure differs from the stored outputs.
