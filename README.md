# Credit Card Fraud Detection

Finding fraudulent transactions in a heavily imbalanced dataset using Python, scikit-learn, imbalanced-learn and XGBoost.

Dataset: [ULB Credit Card Fraud (Kaggle)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud/data). It has 284,807 European card transactions from September 2013. `V1`–`V28` are PCA components, plus `Time`, `Amount` and `Class` (1 = fraud).

## Quick start

```bash
pip install -r requirements.txt
python fraud_detection.py      # downloads the 150 MB CSV to data/ on first run (~1.5 min total)
```

If you'd rather use the Kaggle download, put `creditcard.csv` in `data/` yourself. The script writes `results/metrics.csv`, `results/pr_curves.png` and `results/threshold_tradeoff.png`.

## Method

1. **Imbalance check.** There are 492 frauds out of 284,807 transactions (**0.173%**). A model that predicts "not fraud" every time is 99.83% accurate, so accuracy is not reported.
2. **Split.** A stratified 60 / 20 / 20 train / validation / test split. Thresholds are picked on validation only, and every number below is from the untouched test set (99 frauds).
3. **Handling the imbalance**
   - Logistic Regression with `class_weight="balanced"` (with a StandardScaler)
   - Logistic Regression with **SMOTE**, applied only to training data inside an `imblearn` pipeline
   - Random Forest with `class_weight="balanced_subsample"`
   - XGBoost with `scale_pos_weight = #normal / #fraud` (≈ 578)
4. **Metrics.** Precision, Recall, F1, F2 and PR-AUC (average precision).
5. **Threshold tuning.** Each model's threshold is set to maximise **F2** on validation. F2 weights recall twice as much as precision because a missed fraud usually costs more than a false alarm.

## Results (test set)

| Model | Threshold | Precision | Recall | F1 | F2 | PR-AUC | TP | FP | FN |
|---|---|---|---|---|---|---|---|---|---|
| LogReg (class_weight) | 0.5 | 0.064 | 0.909 | 0.120 | 0.251 | 0.758 | 90 | 1310 | 9 |
| LogReg (class_weight) | **0.999** (tuned) | 0.726 | 0.828 | 0.774 | 0.806 | 0.758 | 82 | 31 | 17 |
| LogReg (SMOTE) | 0.5 | 0.062 | 0.909 | 0.116 | 0.243 | 0.764 | 90 | 1364 | 9 |
| LogReg (SMOTE) | **1.000** (tuned) | 0.739 | 0.828 | 0.781 | 0.809 | 0.764 | 82 | 29 | 17 |
| Random Forest | 0.5 | 0.963 | 0.788 | 0.867 | 0.818 | **0.873** | 78 | 3 | 21 |
| Random Forest | **0.103** (tuned) | 0.741 | **0.869** | 0.800 | **0.840** | **0.873** | 86 | 30 | 13 |
| XGBoost | 0.5 | 0.931 | 0.818 | 0.871 | 0.839 | 0.865 | 81 | 6 | 18 |
| XGBoost | **0.107** (tuned) | 0.830 | 0.838 | 0.834 | 0.837 | 0.865 | 83 | 17 | 16 |

### Random Forest vs XGBoost: threshold tuning

| | Random Forest | XGBoost |
|---|---|---|
| Tuned threshold | 0.103 | 0.107 |
| Recall (0.5 → tuned) | 0.788 → **0.869** | 0.818 → 0.838 |
| Precision (0.5 → tuned) | 0.963 → 0.741 | 0.931 → **0.830** |
| F2 (0.5 → tuned) | 0.818 → **0.840** | 0.839 → 0.837 |
| Extra frauds caught | +8 | +2 |
| Extra false alarms | +27 | +11 |

Both models end up with a threshold of about 0.1. Random Forest gains much more from tuning: it catches the most fraud of any model (86.9% recall) and has the best F2. XGBoost moves less. It starts with higher recall, keeps better precision after tuning (17 false alarms vs 30), and its F2 stays flat. Pick Random Forest if missed fraud is the main cost, or XGBoost if analysts' time on false alarms matters more.

![PR curves](results/pr_curves.png)
![Threshold trade-off](results/threshold_tradeoff.png)

## Takeaways

- **The tree models win on PR-AUC** (0.87 vs 0.76 for logistic regression), and PR-AUC does not depend on the threshold.
- **Lowering the threshold catches more fraud.** For Random Forest, moving from 0.5 to 0.103 raises recall from 78.8% to 86.9%. That is 8 more frauds caught out of 99, at the cost of 27 more false alarms out of about 57,000 normal transactions.
- **Tuning can go either way.** With balanced weights or SMOTE, logistic regression is very aggressive at 0.5 (1,300+ false alarms), so F2 tuning *raises* the threshold. That cuts false positives by about 97% and recall falls by 8 points.
- **SMOTE vs class weights** made almost no difference for logistic regression. Class weights are simpler and quicker.
- **For XGBoost, tuning barely changed F2** (0.839 → 0.837). Its threshold was tuned on only about 98 validation frauds, so small differences like this are noise. Cross-validated thresholds would give a steadier estimate.

## Limitations

- The split is random, not by time. A real deployment should train on earlier transactions and test on later ones.
- Hyperparameters are reasonable defaults and were not searched.
- With only 99 frauds in the test set, each fraud is about 1 point of recall.
