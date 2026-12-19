# Cancellation Risk Prediction — Model Card

## 1. Model Overview

- **Project:** Zomato Order Intelligence
- **Task:** Binary classification
- **Target:** `cancelled`
- **Prediction point:** Order placement
- **Selected algorithm:** Logistic Regression
- **Saved artifact:** `models/cancellation_model.joblib`
- **Decision threshold:** 0.75

The model estimates cancellation probability using information available when an order is placed.

This project uses synthetic data and does not represent actual Zomato customer or operational records.

## 2. Dataset Information

| Attribute | Value |
|---|---:|
| Cleaned records | 11,975 |
| Features | 21 |
| Cancelled orders | 784 |
| Completed orders | 11,191 |
| Cancellation rate | 6.55% |
| Missing values after cleaning | 0 |
| Duplicate rows after cleaning | 0 |

The official Part A split contains 11,960 records. Fifteen clean records are excluded from the official split.

## 3. Feature Selection

The model uses 12 features:

1. `city`
2. `items`
3. `order_value_inr`
4. `distance_km`
5. `weather`
6. `payment_mode`
7. `promo_used`
8. `order_hour`
9. `order_day`
10. `is_weekend`
11. `order_month`
12. `time_of_day`

### Excluded Features

- `cancelled`: Target variable.
- `refund_issued`: Potential target leakage.
- `delivery_time_min`: Not available at order placement.
- `order_id`, `customer_id`, `restaurant_id`: Identifiers.
- `order_ts`: Replaced by derived time features.
- `prep_time_min`, `rider_load`: Not assumed to be available at prediction time.

## 4. Data Splitting

The official Part A split is used for the neural and classical model comparison.

| Split | Records |
|---|---:|
| Training | 7,176 |
| Validation | 2,392 |
| Testing | 2,392 |
| Total | 11,960 |

The split assignments are maintained in `docs/partB/cancellation_split_ids.csv`.

The split audit verifies that there is no overlap between training, validation and testing order IDs.

## 5. Preprocessing

The saved Logistic Regression pipeline contains:

### Numerical preprocessing
- Median imputation.
- StandardScaler.

### Categorical preprocessing
- Most-frequent imputation.
- OneHotEncoder.
- `handle_unknown="ignore"`.

Preprocessing is included inside the saved scikit-learn pipeline.

## 6. Models Evaluated

The broader model comparison includes:

- Dummy Classifier.
- Logistic Regression.
- Random Forest.
- XGBoost.
- SMOTE + XGBoost.
- ADASYN + XGBoost.

Logistic Regression is retained in the current API artifact.

## 7. Model Comparison Experiment

The recorded comparison experiment produced the following results:

| Model | Average Precision | ROC-AUC | Accuracy | F1 |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.1800 | 0.7392 | 0.7069 | 0.2202 |
| XGBoost | 0.1754 | 0.7345 | 0.9331 | 0.0909 |
| SMOTE + XGBoost | 0.1664 | 0.7078 | 0.9327 | 0.0694 |
| ADASYN + XGBoost | 0.1569 | 0.7043 | 0.9327 | 0.0694 |
| Random Forest | 0.1500 | 0.7244 | 0.8842 | 0.2369 |
| Dummy Baseline | 0.0652 | 0.5000 | 0.9348 | 0.0000 |

These values belong to the recorded model-comparison experiment and should not be confused with the separate final saved-artifact evaluation.

## 8. Threshold Selection and Business Cost

The saved cancellation model uses a decision threshold of **0.75**.

The business-cost experiment assumes:

- False Negative cost: ₹120.
- False Positive cost: ₹15.

The estimated cost is calculated as:

`Total Cost = (False Negatives × 120) + (False Positives × 15)`

### Recorded Business Cost Comparison

| Threshold | False Negatives | False Positives | Estimated Cost |
|---:|---:|---:|---:|
| 0.55 | 64 | 503 | ₹15,225 |
| 0.60 | 79 | 404 | ₹15,540 |
| 0.65 | 91 | 306 | ₹15,510 |
| 0.70 | 103 | 229 | ₹15,795 |
| 0.75 | 112 | 152 | ₹15,720 |
| 0.80 | 125 | 91 | ₹16,365 |

Threshold 0.55 has the lowest estimated cost among the recorded candidates.

However, the saved API artifact retains threshold 0.75. The cost comparison is an analytical experiment and does not automatically change the deployed model configuration.

## 9. Final Saved Model Configuration

The saved artifact `models/cancellation_model.joblib` was inspected.

Its structure contains:

- `pipeline`
- `threshold`
- `feature_columns`

Verified configuration:

| Property | Value |
|---|---|
| Algorithm | Logistic Regression |
| Class weighting | balanced |
| Maximum iterations | 1,500 |
| Random state | 42 |
| Threshold | 0.75 |
| Input features | 12 |

The saved pipeline includes numerical and categorical preprocessing.

## 10. Neural Network Challenger

A PyTorch multilayer perceptron was evaluated separately using the shared Part A order IDs.

The neural challenger achieved:

- Average Precision: 0.2147
- ROC-AUC: 0.7345
- Recall: 0.3758
- F1-score: 0.2885

The neural model achieved higher recall but did not outperform Logistic Regression across all reported evaluation metrics.

Detailed results are available in `reports/partB_neural_challenger.md`.

## 11. Explainability and Monitoring

Supporting analysis includes:

- SHAP feature importance.
- SHAP summary visualization.
- XGBoost feature importance.
- Cancellation threshold comparison.
- Business-cost comparison.
- Fairness evaluation by city.
- Drift monitoring.

Supporting files are stored in `docs/partB/`.

## 12. Limitations

- The dataset is synthetic.
- Cancellation cases are relatively rare.
- False positives and false negatives have different business implications.
- Random splitting does not fully simulate future-period deployment.
- Real-world probability calibration has not been established.
- Business costs are illustrative assumptions.
- Operational impact has not been validated on actual Zomato data.

## 13. Future Improvements

- Perform chronological validation.
- Evaluate probability calibration.
- Reassess business-cost assumptions with operational evidence.
- Monitor model performance and data drift.
- Evaluate fairness across cities.
- Validate on representative real-world data before production use.

## 14. Conclusion

Logistic Regression remains the current saved cancellation model in the project API.

The saved artifact uses a threshold of 0.75 and 12 order-placement features.

The project also evaluates alternative classifiers, resampling strategies, a neural-network challenger, explainability and business-cost trade-offs.

The model should be treated as an experimental system trained on synthetic data, not as a validated production cancellation predictor.