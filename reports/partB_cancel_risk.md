# Part B — Cancellation Risk Classification

## 1. Objective

Build a binary classification model to estimate whether a food delivery order will be cancelled.

The target variable is `cancelled`:

- `0`: Order completed.
- `1`: Order cancelled.

The task uses the official Part A train/test order IDs to prevent data leakage and ensure consistent evaluation.

## 2. Dataset and Split

The clean dataset contains 11,975 records. The 15 records outside the official Part A split were excluded.

| Split | Orders | Cancellation rate | Cancellations |
|---|---:|---:|---:|
| Training | 7,176 | 6.55% | 470 |
| Validation | 2,392 | 6.52% | 156 |
| Testing | 2,392 | 6.56% | 157 |
| **Total** | **11,960** | — | **783** |

The official Part A training pool was divided into training and validation subsets. The official Part A test set was kept separate.

A shared split file was saved at:

`docs/partB/cancellation_split_ids.csv`

The train, validation and test order IDs were checked for overlap. The audit passed.

## 3. Features and Preprocessing

The classifier uses 12 input features:

- City
- Number of items
- Order value
- Delivery distance
- Weather
- Payment mode
- Promotion usage
- Order hour
- Order day
- Weekend indicator
- Order month
- Time of day

The preprocessing pipeline handles numerical and categorical features separately. Numerical features are imputed and scaled, while categorical features are imputed and one-hot encoded.

## 4. Model Experiments

The following approaches were evaluated using validation Average Precision:

| Model | Sampling | Validation AP | Validation ROC-AUC |
|---|---|---:|---:|
| Logistic Regression | None | **0.1800** | **0.7392** |
| XGBoost | None | 0.1754 | 0.7345 |
| SMOTE + XGBoost | SMOTE | 0.1664 | 0.7078 |
| ADASYN + XGBoost | ADASYN | 0.1569 | 0.7043 |
| Random Forest | None | 0.1500 | 0.7244 |
| Dummy Baseline | None | 0.0652 | 0.5000 |

Logistic Regression was selected based on validation Average Precision.

SMOTE and ADASYN did not improve validation Average Precision in these experiments.

## 5. Threshold Selection

The classification threshold was selected using validation F1-score.

- Selected threshold: **0.75**
- Validation precision: 0.2245
- Validation recall: 0.2821
- Validation F1-score: 0.2500

The threshold was selected using validation data only. The test set was not used for threshold tuning.

## 6. Final Test Evaluation

The selected Logistic Regression model was evaluated on the untouched Part A test set.

| Metric | Test result |
|---|---:|
| Accuracy | 0.9009 |
| Average Precision | 0.2252 |
| ROC-AUC | 0.7563 |
| Precision | 0.2753 |
| Recall | 0.3121 |
| F1-score | 0.2925 |

### Confusion Matrix

| | Predicted completed | Predicted cancelled |
|---|---:|---:|
| Actual completed | 2,106 | 129 |
| Actual cancelled | 108 | 49 |

The model identified 49 of the 157 cancelled test orders.

Accuracy alone is not sufficient for judging this model because cancellations represent only around 6.6% of the dataset. Average Precision, recall and F1-score are also reported.

## 7. Business Cost Analysis

For an illustrative business-cost analysis, the following assumptions were used:

- False-negative cost: ₹120
- False-positive cost: ₹15

Test-set results:

- False negatives: 108
- False positives: 129
- Estimated test cost: **₹14,805**

This is an illustrative estimate based on assumed costs, not an observed financial loss.

The selected threshold optimizes validation F1, not minimum business cost.

## 8. Model Explainability

SHAP analysis was used to examine feature contributions.

The leading features by mean absolute SHAP value were:

| Feature | Mean absolute SHAP |
|---|---:|
| Distance | 0.499681 |
| Order value | 0.473721 |
| COD payment mode | 0.423729 |
| Promotion usage | 0.283572 |
| Heavy rain | 0.189092 |
| Order hour | 0.100837 |
| Order day | 0.089919 |
| Order month | 0.079425 |
| Mumbai city | 0.076154 |
| Number of items | 0.071233 |

These values indicate model influence, not causal effects.

## 9. Saved Artifacts

- `models/cancellation_model.joblib`
- `docs/partB/cancellation_split_ids.csv`
- `docs/partB/cancellation_model_comparison.csv`
- `docs/partB/cancellation_threshold_comparison.csv`
- `docs/partB/cancellation_business_cost.csv`
- `docs/partB/cancellation_shap_importance.csv`

## 10. Conclusion

Logistic Regression achieved a test Average Precision of 0.2252 and ROC-AUC of 0.7563. It was the strongest candidate by validation Average Precision among the evaluated models.

The model provides a baseline cancellation-risk prediction system. Its moderate recall and precision indicate that further improvements are possible, particularly for identifying the minority cancellation class.
