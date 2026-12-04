
# ETA Prediction Model Card

## 1. Model Overview

- Project: Zomato Order Intelligence
- Model task: Delivery time prediction (ETA)
- Scenario: Order placement prediction
- Selected model: Linear Regression
- Dataset: Synthetic food delivery dataset
- Target variable: delivery_time_min

The model estimates delivery time using information available at order placement.

## 2. Dataset

- Original cleaned dataset: 11,975 orders
- Completed orders used: 11,191
- Cancelled orders excluded: 784
- Training samples: 6,714
- Validation samples: 2,238
- Test samples: 2,239

Cancelled orders were excluded because their delivery-time values do not represent completed deliveries.

## 3. Features

The model uses 11 features:

- distance_km
- avg_prep_min
- weather
- city
- order_hour
- is_peak_hour
- items
- order_day
- is_weekend
- order_month
- time_of_day

Restaurant average preparation time was joined using restaurant_id.

Actual prep_time_min and rider_load were excluded because they may not be available at order placement.

## 4. Models Compared

Three regression models were evaluated:

1. Dummy Regressor (mean baseline)
2. Linear Regression
3. Random Forest Regressor

## 5. Validation Results

| Model | MAE | RMSE | R2 |
|---|---:|---:|---:|
| Dummy Baseline | 11.489 | 14.670 | -0.000 |
| Linear Regression | 4.696 | 6.128 | 0.825 |
| Random Forest | 4.938 | 6.397 | 0.810 |

Linear Regression was selected based on the lowest validation MAE.

## 6. Final Test Results

Selected model: Linear Regression

- Test MAE: 4.484 minutes
- Test RMSE: 5.848 minutes
- Test R2: 0.823

The model achieved an average absolute prediction error of approximately 4.48 minutes on the held-out test dataset.

## 7. Preprocessing

- Numerical features: median imputation and standard scaling.
- Categorical features: most-frequent imputation and one-hot encoding.
- Preprocessing was fitted within the training pipeline.
- Unknown categorical values are handled using handle_unknown="ignore".

## 8. Limitations

- The dataset is synthetic, not actual Zomato operational data.
- Evaluation used a random train/validation/test split.
- Performance on real-world or future-period data may differ.
- The model has not been tested in production.
- ETA estimates may be affected by unexpected traffic, restaurant delays and operational changes.

## 9. Conclusion

Linear Regression performed best among the evaluated models on validation data.

Its final test MAE was 4.484 minutes, RMSE was 5.848 minutes and R2 was 0.823.

These results are promising for this synthetic dataset, but additional evaluation on real-world or time-based holdout data is necessary before production use.

## 10. Model Status

Scenario A (Order Placement ETA): Evaluated successfully.

Scenario B (Updated ETA using actual preparation time and rider load): Evaluated successfully.

## 11. Scenario B: Updated ETA Model

Scenario B estimates delivery time after actual preparation time and rider workload become available.

Additional features:

- prep_time_min
- rider_load

Total features: 13

The model uses the same completed-order dataset and train/validation/test split as Scenario A.

## 12. Scenario B Validation Results

| Model | MAE | RMSE | R2 |
|---|---:|---:|---:|
| Dummy Baseline | 11.489 | 14.670 | -0.000 |
| Linear Regression | 3.636 | 4.929 | 0.887 |
| Random Forest | 3.947 | 5.290 | 0.870 |

Linear Regression was selected based on the lowest validation MAE.

## 13. Scenario B Final Test Results

Selected model: Linear Regression

- Test MAE: 3.506 minutes
- Test RMSE: 4.709 minutes
- Test R2: 0.886

## 14. Scenario Comparison

| Metric | Scenario A | Scenario B |
|---|---:|---:|
| Features | 11 | 13 |
| Test MAE | 4.484 | 3.506 |
| Test RMSE | 5.848 | 4.709 |
| Test R2 | 0.823 | 0.886 |

Scenario B reduced test MAE by approximately 21.8% compared with Scenario A.

This improvement demonstrates the value of actual preparation time and rider workload information in the synthetic dataset.

## 15. Updated Model Status

- Scenario A (Order Placement ETA): Evaluated successfully.
- Scenario B (Updated ETA): Evaluated successfully.
- Best model in both scenarios: Linear Regression.

Both scenarios require further validation on real-world and time-based holdout data before production use.
