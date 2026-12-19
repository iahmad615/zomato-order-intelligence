# ETA Prediction — Model Card

## 1. Model Overview

This model predicts estimated food delivery time in minutes for Zomato-style orders.

The project evaluates two ETA modelling scenarios:

- **Scenario A — Order Placement:** predicts delivery time using information available at order placement.
- **Scenario B — Updated ETA:** adds additional operational information, including preparation time and rider load.

The project uses a synthetic dataset generated with a deterministic random seed of 2026. Results represent offline evaluation, not guaranteed real-world delivery performance.

## 2. Intended Use

Potential uses include:

- Estimating delivery time for an order.
- Supporting delivery-time planning.
- Comparing ETA performance across cities and distance ranges.
- Studying the effect of operational features on delivery-time predictions.

The model should be treated as a decision-support component, not a guaranteed delivery-time commitment.

## 3. Dataset

The project uses the processed order dataset:

- Clean orders: 11,975
- Completed orders: 11,191
- Cancelled orders: 784
- Target: `delivery_time_min`

Cancelled orders are not suitable for supervised delivery-time regression and are excluded from ETA target modelling.

The ETA experiment uses completed-order records and the project's documented train, validation and test split.

## 4. Feature Engineering

The feature builder is implemented in `src/features.py`.

The function signature is:

```python
build_features(df, freq_counts)
```

Restaurant frequency is calculated using training data and incorporated into the feature pipeline.

The feature builder also supports prediction requests where `restaurant_id` is not supplied by using the saved training-frequency information.

### Scenario A — Order Placement

Features:

- `distance_km`
- `avg_prep_min`
- `weather`
- `city`
- `order_hour`
- `is_peak_hour`
- `items`
- `order_day`
- `is_weekend`
- `order_month`
- `time_of_day`

### Scenario B — Updated ETA

Scenario B extends the feature set with:

- `prep_time_min`
- `rider_load`

These additional operational features provide information that may improve ETA estimation after order placement.

## 5. Model Evaluation

The latest artifact audit produced the following test results.

| Metric | Scenario A | Scenario B |
|---|---:|---:|
| Test rows | 2,235 | 2,235 |
| MAE | 4.5310 min | 3.4712 min |
| RMSE | 5.8981 min | 4.7430 min |
| R² | 0.8255 | 0.8871 |

Scenario B reduces test MAE by approximately **23.4%** compared with Scenario A.

Scenario B also achieves a higher R² and lower RMSE in this evaluation.

## 6. Advanced Model Experiments

The advanced experiment workflow evaluates multiple regression approaches.

Models and techniques include:

- Linear Regression
- K-Nearest Neighbours
- Ridge Regression
- Lasso Regression
- ElasticNet
- Random Forest with OOB evaluation
- Ridge Grid Search
- Random Forest Randomized Search
- XGBoost with early stopping

### Advanced experiment comparison

| Model | Test MAE | Test RMSE | Test R² |
|---|---:|---:|---:|
| Lasso | 4.5328 | 5.8981 | 0.8255 |
| ElasticNet | 4.5332 | 5.8991 | 0.8254 |
| Ridge Grid Search | 4.5335 | 5.9004 | 0.8253 |
| Ridge | 4.5335 | 5.9004 | 0.8253 |
| Linear Regression | 4.5342 | 5.9009 | 0.8253 |
| XGBoost Early Stopping | 4.6389 | 5.9859 | 0.8202 |
| Random Forest Randomized Search | 4.7364 | 6.0999 | 0.8133 |
| Random Forest OOB | 4.7837 | 6.1655 | 0.8093 |
| KNN | 6.0103 | 7.7412 | 0.6993 |

These are Scenario A advanced comparison results. They are reported separately from the Scenario B artifact audit.

The advanced experiments did not overwrite the existing API model artifacts.

## 7. Cross-Validation and Hyperparameter Tuning

The advanced workflow includes:

- Five-fold cross-validation for the evaluated baseline regression models.
- Ridge Regression Grid Search.
- Random Forest Randomized Search.
- Random Forest out-of-bag evaluation.
- XGBoost early stopping using validation data.

Search results and experiment outputs are saved under:

`reports/eta_advanced/`

## 8. Residual Analysis

Residual analysis is performed to understand prediction errors across different operating conditions.

Generated reports:

- `docs/partB/eta_residuals_by_city.csv`
- `docs/partB/eta_residuals_by_distance.csv`

These reports support analysis of whether ETA errors vary by city or delivery-distance group.

## 9. Reproducibility and Artifact Integrity

The project records experiment information and dataset hashes.

Relevant outputs:

- `experiments/experiment_log.csv`
- `docs/partB/eta_artifact_hash_report.csv`
- `reports/eta_advanced/experiment_log.json`

The artifact audit records model file hashes and sizes to support reproducibility and integrity checks.

## 10. Saved Model Artifacts

The project maintains the following ETA artifacts:

- `models/eta_order_placement.joblib`
- `models/eta_updated.joblib`
- `models/eta_pipeline.joblib`

The advanced experiment workflow is kept separate from the existing API artifacts.

Model files should only be replaced after evaluation and compatibility checks.

## 11. API Integration

The project exposes ETA prediction through the FastAPI endpoint:

`POST /predict/eta`

The deployed API is available at:

`https://zomato-order-intelligence.onrender.com`

Interactive API documentation:

`https://zomato-order-intelligence.onrender.com/docs`

The API validates request inputs and returns an ETA prediction.

Deployment availability confirms that the service is hosted; it does not establish production-grade accuracy on real customer orders.

## 12. Limitations

- The dataset is synthetic and may not represent real-world Zomato operations.
- Real delivery times can be affected by traffic, restaurant delays, rider availability and unexpected events.
- Scenario B uses additional operational information that may not be available at initial order placement.
- Offline metrics do not guarantee the same performance in live conditions.
- Performance should be monitored when the model is used with new data.

## 13. Future Improvements

Potential improvements include:

- Evaluation on real-world delivery data.
- Time-based validation using chronological order history.
- Monitoring prediction errors over time.
- Additional traffic and restaurant workload features.
- Periodic model retraining after drift evaluation.
- Calibration of ETA uncertainty and prediction intervals.

## 14. Conclusion

The ETA experiments demonstrate that feature availability has a meaningful impact on delivery-time prediction.

Scenario A achieves a test MAE of 4.5310 minutes, while Scenario B achieves a lower test MAE of 3.4712 minutes.

The project also includes cross-validation, hyperparameter tuning, residual analysis, experiment tracking and artifact integrity reporting.

The existing API model artifacts remain separate from the advanced comparison experiments.