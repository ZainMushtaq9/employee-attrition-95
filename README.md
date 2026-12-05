# Employee Attrition Prediction: 87.98% Accuracy, 42% of Leavers Caught

Predict whether an employee leaves, on 1,470 HR records — Logistic Regression beats MLP and every tree model, and still catches only 30 of 71 leavers.

## Results

| Model | Test accuracy | Precision (macro) | Recall (macro) | F1 (macro) | ROC-AUC | CV accuracy (5-fold) |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.8798 | 0.8058 | 0.6951 | 0.7310 | 0.8227 | 0.8824 |
| MLP | 0.8526 | 0.7250 | 0.6675 | 0.6887 | 0.7517 | — |
| AdaBoost | 0.8481 | 0.7143 | 0.6249 | 0.6493 | 0.7879 | — |
| KNN k=5 | 0.8435 | 0.7057 | 0.5596 | 0.5689 | 0.6877 | — |
| Gradient Boosting | 0.8435 | 0.6996 | 0.5994 | 0.6208 | 0.7995 | — |
| Random Forest | 0.8413 | 0.6905 | 0.5640 | 0.5753 | 0.7702 | — |

- Test set: **441 held-out employees** with **71 leavers**: the best model catches **30** and misses **41** (leaver recall 0.4225).
- The majority baseline is already 0.8390 — the best model adds 4.08 points over guessing "stayed" for everyone.
- Leaving concentrates in the new: attrition is 0.2886 in the first two years against 0.0813 after ten; Sales Representatives leave at 0.3976, overtime workers at 0.3053.
- Final live demo in the notebook: **2/3 CORRECT** on the first three held-out test employees.

## Data

HR records in `HR-Employee-Attrition.csv` (1,470 rows): age, role, income, satisfaction scores, tenure and more, with an attrition flag. Only 237 employees (16.12%) left. The file is **not** shipped in the repository — place it beside the notebook before running. Missing values 0, exact duplicates 0; four constant columns (EmployeeCount, EmployeeNumber, Over18, StandardHours) dropped before modelling.

![Test accuracy by model](figures/model-comparison.png)

![Confusion matrix, Logistic Regression](figures/confusion-matrix.png)

![Random Forest top 15 feature importances](figures/feature-importance.png)

![Attrition rate by years-at-company band](figures/attrition-rate-by-years-band.png)

## Files

- `40-employee-attrition-95-github.ipynb` — the full analysis, 34 code cells, executed with stored outputs (0 errors).
- `REPORT.md` — the complete report: gap, innovation, methodology, dataset, results, validation, prediction demo, future plan, references, and rerun notes.
- `figures/` — the notebook's plot outputs: attrition-rate-by-years-band.png, confusion-matrix.png, feature-importance.png, model-comparison.png.

## Rerunning

Python 3.12 with NumPy, pandas, Matplotlib, Seaborn and scikit-learn. Place `HR-Employee-Attrition.csv` in the same folder as the notebook and run it top to bottom — it regenerates `results_summary.csv`. All random seeds are fixed (`random_state=42`), so a rerun gives the same numbers.
