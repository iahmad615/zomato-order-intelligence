# Fairness Evaluation — Zomato Order Intelligence

## 1. Objective

The objective of this evaluation is to examine whether the cancellation prediction model performs consistently across different operational groups.

City-wise evaluation is performed using the same held-out test dataset and saved cancellation model.

## 2. Evaluation Methodology

- Dataset: `data/processed/clean_orders.csv`
- Model: Logistic Regression
- Decision threshold: 0.65
- Test size: 20%
- Random state: 42
- Stratification: Enabled
- Evaluation groups: Bengaluru, Delhi, Hyderabad, Mumbai, Pune

The original training and validation split configuration was reproduced to ensure that fairness metrics were calculated on the same test records.

## 3. Evaluation Metrics

The following metrics were calculated:

- Accuracy
- Precision
- Recall
- F1-score
- False Positive Rate (FPR)
- False Negative Rate (FNR)

Sample count and actual cancellation rate were also included for context.

## 4. City-wise Results

| City | Samples | Precision | Recall | F1-score | FPR | FNR |
|---|---:|---:|---:|---:|---:|---:|
| Bengaluru | 483 | 0.2453 | 0.4643 | 0.3210 | 0.0879 | 0.5357 |
| Delhi | 470 | 0.1304 | 0.2609 | 0.1739 | 0.0895 | 0.7391 |
| Hyderabad | 432 | 0.2807 | 0.5000 | 0.3596 | 0.1025 | 0.5000 |
| Mumbai | 515 | 0.1963 | 0.5676 | 0.2917 | 0.1799 | 0.4324 |
| Pune | 495 | 0.2222 | 0.4324 | 0.2936 | 0.1223 | 0.5676 |

## 5. Key Observations

1. Hyderabad achieved the highest F1-score of 0.3596.
2. Delhi recorded the lowest recall of 0.2609.
3. Mumbai recorded the highest recall of 0.5676.
4. Mumbai also recorded the highest false positive rate of 0.1799.
5. Bengaluru recorded the lowest false positive rate of 0.0879.

These differences indicate variation in model performance across cities and should be investigated further.

## 6. Limitations

- The project uses synthetic data and does not represent actual Zomato production data.
- City is an operational grouping variable, not a substitute for protected demographic attributes.
- Differences in metrics do not independently establish discrimination or unfairness.
- Group-level sample sizes and cancellation prevalence can affect metric comparisons.
- Further evaluation on representative real-world data would be necessary before drawing production fairness conclusions.

## 7. Output Files

- Evaluation script: `src/fairness_evaluation.py`
- Evaluation report: `data/processed/fairness_city_report.csv`
- Documentation: `docs/fairness_evaluation.md`

## 8. Conclusion

The city-wise evaluation identifies differences in cancellation prediction performance across the five cities. Delhi's lower recall and Mumbai's higher false positive rate are notable areas for further investigation.

This evaluation provides an initial operational fairness audit for the synthetic Zomato Order Intelligence project. It does not establish formal demographic fairness or production readiness.