# Part B — ETA Prediction Model

## 1. Objective

The objective is to predict food delivery order completion time using regression models.

Two prediction scenarios were evaluated:

- **Scenario A — Order Placement:** Uses information available when the customer places an order.
- **Scenario B — Updated ETA:** Uses additional preparation-time information to improve the estimate.

Both scenarios use the official Part A order split to maintain consistent evaluation.

## 2. Dataset and Split Audit

The official Part A split contains 11,960 orders:

| Dataset | Orders |
|---|---:|
| Part A training IDs | 9,568 |
| Part A testing IDs | 2,392 |
| Total | 11,960 |

The clean dataset contains 11,975 records. The 15 records outside the official Part A split were excluded.

ETA prediction was restricted to completed orders because cancelled orders do not have a completed delivery duration.

| ETA subset | Orders |
|---|---:|
| Training | 6,706 |
| Validation | 2,236 |
| Testing | 2,235 |
| Total completed orders used | 11,177 |

The validation set was created only from the Part A training pool. The official Part A test pool remained separate.

The training, validation and testing order IDs were checked for overlap. The audit passed.

## 3. Features

### Scenario A — Order Placement

The model uses information available at order placement:

- Delivery distance
- Average preparation time
- Weather
- City
- Order hour
- Peak-hour indicator
- Number of items
- Order day
- Weekend indicator
- Order month
- Time of day

### Scenario B — Updated ETA

Scenario B adds updated preparation-time information to the order-placement features.

This additional information allows the model to refine the initial delivery-time estimate.

## 4. Model Experiments

The following regression models were evaluated:

- Dummy Regressor baseline
- Linear Regression
- Random Forest Regressor
- XGBoost Regressor

Model selection was performed using validation performance.

## 5. Scenario A — Order Placement Results

### Validation Results

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Dummy Regressor | 11.215 | 14.351 | -0.0004 |
| Linear Regression | 4.567 | 5.902 | 0.8308 |
| Random Forest | 4.836 | 6.209 | 0.8128 |
| XGBoost | 4.792 | 6.139 | 0.8170 |

**Selected model:** Linear Regression

### Final Test Results

| Metric | Result |
|---|---:|
| MAE | 4.536 minutes |
| RMSE | 5.902 minutes |
| R² | 0.8252 |

The model's predictions had an average absolute error of approximately 4.54 minutes on the held-out test set.

Saved artifact: `models/eta_order_placement.joblib`

## 6. Scenario B — Updated ETA Results

### Validation Results

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Dummy Regressor | 11.215 | 14.351 | -0.0004 |
| Linear Regression | 3.572 | 4.856 | 0.8854 |
| Random Forest | 3.932 | 5.252 | 0.8660 |
| XGBoost | 3.742 | 5.043 | 0.8765 |

**Selected model:** Linear Regression

### Final Test Results

| Metric | Result |
|---|---:|
| MAE | 3.4704 minutes |
| RMSE | 4.7458 minutes |
| R² | 0.8870 |

Saved artifact: `models/eta_updated.joblib`

## 7. Scenario Comparison

| Metric | Scenario A | Scenario B |
|---|---:|---:|
| Test MAE | 4.5360 | 3.4704 |
| Test RMSE | 5.9020 | 4.7458 |
| Test R² | 0.8252 | 0.8870 |

Scenario B achieved lower MAE and RMSE and higher R² than Scenario A.

The updated preparation-time information improved the ETA prediction results on the held-out test set.

## 8. Leakage Prevention

- Only completed orders were used for ETA training and evaluation.
- The official Part A test order IDs were preserved.
- Validation data was separated from the training pool.
- Preprocessing and model selection were performed without fitting on the test set.
- Both scenarios used the same training, validation and testing order IDs.
- The split ID overlap check passed.

## 9. Saved Artifacts

- `models/eta_order_placement.joblib`
- `models/eta_updated.joblib`

## 10. Conclusion

Linear Regression was the best validation candidate in both ETA scenarios.

Scenario A achieved a test MAE of 4.536 minutes, while Scenario B improved it to 3.4704 minutes.

The updated ETA scenario achieved an R² of 0.8870, demonstrating improved predictive performance when additional preparation-time information is available.