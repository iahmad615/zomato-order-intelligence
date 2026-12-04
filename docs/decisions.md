
# Project Decision Log — Zomato Order Intelligence

This document records important technical and analytical decisions made during the development of the project.

## 1. Synthetic Dataset

**Decision:** Use a project-generated synthetic food-delivery dataset.

**Reason:** A reproducible dataset allows controlled experimentation without relying on private customer or operational records.

**Trade-off:** Results may not represent real-world Zomato operations.

## 2. Data Cleaning

**Decision:** Preserve the original raw dataset and create a separate cleaned dataset.

**Reason:** Keeping raw data unchanged supports reproducibility and makes the cleaning process auditable.

**Actions:**
- Removed 400 exact duplicate rows.
- Removed 25 rows with zero items.
- Converted order values into numeric format.
- Standardized city and categorical values.
- Imputed missing numerical and weather values.
- Handled invalid negative distances.
- Created time-based features.

**Final Dataset:** 11,975 rows and 21 columns, with zero missing values and duplicate rows.

## 3. Cancellation Prediction Point

**Decision:** Predict cancellation risk at order placement.

**Reason:** The objective is to estimate risk using information available when an order is placed.

**Trade-off:** Features that become available only after order placement cannot be used.

## 4. Leakage Prevention

**Decision:** Exclude `refund_issued` and `delivery_time_min` from cancellation prediction.

**Reason:**
- `refund_issued` is directly related to the cancellation outcome in the synthetic data.
- `delivery_time_min` is a future outcome unavailable at order placement.

Order identifiers and features not assumed to be available at prediction time were also excluded.

## 5. Model Evaluation Strategy

**Decision:** Use a stratified 60/20/20 train-validation-test split.

**Reason:** Separate validation data supports model and threshold selection while preserving an untouched test set for final evaluation.

**Random State:** 42

**Limitation:** The current split is random rather than chronological.

## 6. Model Comparison

**Decision:** Compare a DummyClassifier baseline, Logistic Regression and Random Forest.

**Reason:** The baseline establishes a reference point, while the two classification models provide different approaches to handling the cancellation prediction task.

**Observation:** Logistic Regression achieved higher Average Precision and ROC-AUC than Random Forest in the current experiment. Random Forest achieved higher accuracy and cancellation F1-score at the default threshold.

No model is considered production-ready based on these experiments.

## 7. Class Imbalance

**Decision:** Use class weighting in Logistic Regression and Random Forest.

**Reason:** Cancelled orders represent only approximately 6.55% of the cleaned dataset. Class weighting helps the models account for the minority class.

**Trade-off:** Improved cancellation detection can increase false-positive predictions.

## 8. Threshold Selection

**Decision:** Evaluate multiple Logistic Regression thresholds using validation data.

**Selected Threshold:** 0.65

**Selection Metric:** F1-score

**Reason:** The default threshold of 0.50 is not necessarily appropriate for an imbalanced classification problem.

The selected threshold produced the best F1-score among the tested validation thresholds. Its performance was then evaluated on the untouched test set.

**Limitation:** Business costs of false positives and false negatives have not yet been incorporated.

## 9. Model Limitations

**Decision:** Treat cancellation prediction as an experimental model.

**Reason:**
- The dataset is synthetic.
- Cancellation precision is low.
- The current evaluation is not time-based.
- Real-world calibration and operational impact are unknown.

Further validation is required before any production use.

## 10. Future Technical Improvements

Planned improvements include:

- Chronological model validation.
- Additional classification algorithms.
- Cost-sensitive threshold selection.
- Feature importance and explainability.
- Probability calibration.
- Data drift and model monitoring.
- Evaluation on representative real-world data, if available and appropriately authorized.

---

## Decision Log Status

This log records the current project decisions. Decisions may be revised as new experiments, evaluation results and project requirements become available.
