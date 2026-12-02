# Employee Attrition Prediction — HR Employee Attrition Dataset
An ML notebook with a full 30-cell EDA, model training and validation.
Training and results follow the checked baseline (same ColumnTransformer
preprocessing, same TruncatedSVD with 3 components, same six models, same
70/30 split). Only the variable names were renamed consistently throughout
the notebook, 30 EDA cells (EDA 1–30) were added, and the split was given
the fixed seed 42 — the baseline set no seed, so its
split changed on every run. No new models were added and nothing in the
training pipeline was changed.
- **Dataset:** HR Employee Attrition — 1,470 employees, 35 columns, target `Attrition` (Yes = left, 237; No = stayed, 1,233)
- **Notebook:** `employee-attrition-95.ipynb` (40 code cells, 0 markdown cells, executed, no errors)
- **Full report:** `REPORT.md`
- **Headline result:** the best model (Gradient Boosting) scores **0.8639 test
  accuracy (381/441)** — barely above the 0.8617 majority-class baseline.
  The "95%" figure in the title does not hold on the held-out test set: the
  baseline's score table used training accuracy (Random Forest 1.0000,
  Bagging 0.9806 on train), and this run reports test accuracy instead.
## Results (verified, test set n=441, seed 42)
| Model | Train Acc | Test Acc | Precision (macro) | Recall (macro) | F1 (macro) | ROC-AUC |
|---|---|---|---|---|---|---|
| Gradient Boosting | 0.9038 | **0.8639** | 0.7023 | 0.5908 | 0.6135 | 0.6853 |
| Random Forest | 1.0000 | 0.8594 | 0.6843 | 0.5950 | 0.6164 | 0.6874 |
| MLP | 0.8484 | 0.8549 | 0.6269 | 0.5305 | 0.5280 | 0.7018 |
| AdaBoost | 0.8523 | 0.8526 | 0.6371 | 0.5498 | 0.5582 | 0.6615 |
| KNN | 0.8630 | 0.8458 | 0.6105 | 0.5458 | 0.5526 | 0.6237 |
| Bagging | 0.9806 | 0.8322 | 0.5956 | 0.5586 | 0.5675 | 0.6872 |
Per class (Gradient Boosting, test set, n=441): No (stayed): precision 0.8846,
recall 0.9684, F1 0.9246; Yes (left): precision 0.5200, recall 0.2131,
F1 0.3023. Confusion matrix (test, n=441): [[368, 12], [48, 13]] — the model
misses most leavers (48 of 61). 5-fold CV accuracy (training data):
MLP 0.8465, AdaBoost 0.8377, Random Forest 0.8319, KNN 0.8319, Gradient
Boosting 0.8309, Bagging 0.8241. Majority-class baseline: 0.8617.
## Graphs
![Target balance](outputs/figures/eda05_target_balance.png)
![Attrition rate by OverTime](outputs/figures/eda17_overtime_attrition.png)
![Attrition rate by age band](outputs/figures/eda28_age_bands.png)
![Confusion matrix](outputs/figures/confusion_matrix.png)
![ROC curves](outputs/figures/roc_curves.png)
![Learning curve](outputs/figures/learning_curve.png)
## What's inside
- `employee-attrition-95.ipynb` — clean notebook: 40 code cells only (0 markdown cells), 30 EDA code cells (EDA 1–EDA 30),
ColumnTransformer preprocessing + TruncatedSVD (3 components) + six models (Bagging, KNN, Random Forest, AdaBoost, Gradient Boosting, MLP), validation (5-fold CV, confusion matrix, ROC, classification report, learning curve)
- `data/HR-Employee-Attrition.csv` — dataset (1,470 rows)
- `outputs/figures/` — 28 PNG charts
- `outputs/tables/` — 28 CSV tables (model comparison, CV, classification report, dataset summary, …)
## How to run
```bash
cd 40-employee-attrition-95
~/workspace/venv_nb/bin/python -m nbconvert --to notebook --execute \
employee-attrition-95.ipynb \
--output employee-attrition-95.ipynb \
--ExecutePreprocessor.timeout=1200
```
Runs in a few minutes and regenerates `outputs/figures/` and `outputs/tables/`.
