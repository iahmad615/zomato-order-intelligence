
# Cancellation Risk Prediction — Model Card

## 1. Model Overview

**Project:** Zomato Order Intelligence  
**Model Task:** Binary Classification  
**Target Variable:** `cancelled`  
**Prediction Point:** Order placement

The objective is to estimate the probability that an order may be cancelled using information available when the order is placed.

## 2. Dataset Information

- **Dataset:** Synthetic food-delivery order data
- **Source:** Project-generated dataset
- **Cleaned Dataset:** `data/processed/clean_orders.csv`
- **Total Records:** 11,975
- **Total Features:** 21
- **Missing Values:** 0
- **Duplicate Rows:** 0
- **Cancellation Rate:** Approximately 6.55%

**Important:** This project uses synthetic data and is not based on actual Zomato customer or operational records.

## 3. Feature Selection

The model uses 12 features:

- `city`
- `items`
- `order_value_inr`
- `distance_km`
- `weather`
- `payment_mode`
- `promo_used`
- `order_hour`
- `order_day`
- `is_weekend`
- `order_month`
- `time_of_day`

### Excluded Features

- `cancelled`: Target variable.
- `refund_issued`: Excluded because it leaks information about cancellation.
- `delivery_time_min`: Not available at order placement.
- `order_id`, `customer_id`, `restaurant_id`: Identifiers that could encourage memorization.
- `order_ts`: Replaced by derived time features.
- `prep_time_min`, `rider_load`: Not assumed to be available at prediction time.

## 4. Data Splitting

The dataset was divided using stratified sampling:

| Dataset | Records | Percentage |
|---|---:|---:|
| Training | 7,185 | 60% |
| Validation | 2,395 | 20% |
| Testing | 2,395 | 20% |
| **Total** | **11,975** | **100%** |

Random state: `42`

The validation set was used for threshold selection. The test set was kept separate for final evaluation.

## 5. Preprocessing

### Numerical Features
- StandardScaler

### Categorical Features
- OneHotEncoder
- `handle_unknown="ignore"`

The preprocessing pipeline was fitted only on training data. Validation and test data were transformed using the fitted preprocessor.

## 6. Models Evaluated

### Baseline
- DummyClassifier
- Strategy: `most_frequent`

### Logistic Regression
- Class weighting: `balanced`
- Used for cancellation probability estimation.

### Random Forest
- Number of estimators: `300`
- Class weighting: `balanced`
- Maximum features: `sqrt`
- Minimum samples per leaf: `3`
- Random state: `42`

## 7. Model Evaluation

### Baseline Results

- Accuracy: 0.9344
- The baseline predicts every order as non-cancelled.
- It fails to identify cancelled orders.

### Logistic Regression Results

At the default threshold of 0.50:

| Metric | Score |
|---|---:|
| Accuracy | 0.7132 |
| Precision (Cancellation) | 0.14 |
| Recall (Cancellation) | 0.67 |
| F1-score (Cancellation) | 0.23 |
| Average Precision | 0.2570 |
| ROC-AUC | 0.7774 |

### Random Forest Results

At the default threshold of 0.50:

| Metric | Score |
|---|---:|
| Accuracy | 0.8802 |
| Precision (Cancellation) | 0.23 |
| Recall (Cancellation) | 0.35 |
| F1-score (Cancellation) | 0.28 |
| Average Precision | 0.2112 |
| ROC-AUC | 0.7569 |

## 8. Threshold Selection

The Logistic Regression decision threshold was evaluated using the validation dataset.

The best F1-score among the tested thresholds was obtained at:

**Selected Threshold: 0.65**

Validation metrics at this threshold:

- Precision: 0.2031
- Recall: 0.4204
- F1-score: 0.2739

The threshold was selected using validation data, not test data.

## 9. Final Test Evaluation

Logistic Regression was evaluated on the untouched test set using the selected threshold of 0.65.

| Metric | Result |
|---|---:|
| Accuracy | 0.8547 |
| Precision (Cancellation) | 0.21 |
| Recall (Cancellation) | 0.46 |
| F1-score (Cancellation) | 0.29 |

### Confusion Matrix

| | Predicted: Not Cancelled | Predicted: Cancelled |
|---|---:|---:|
| Actual: Not Cancelled | 1,975 | 263 |
| Actual: Cancelled | 85 | 72 |

The model identified 72 out of 157 cancelled orders in the test set.

However, 263 non-cancelled orders were incorrectly flagged as cancellation risks. This indicates limited precision and a significant false-positive rate.

## 10. Limitations

- The dataset is synthetic and may not represent real-world delivery operations.
- Cancellation examples are relatively rare, creating class imbalance.
- Cancellation precision remains low.
- The evaluation uses a random stratified split rather than a chronological split.
- Real-world performance, calibration and operational impact have not been established.
- The selected threshold is based on F1-score and does not yet account for business costs.

## 11. Future Improvements

- Evaluate additional classification algorithms.
- Explore cost-sensitive threshold selection.
- Perform chronological validation.
- Analyze feature importance and model explainability.
- Evaluate probability calibration.
- Monitor data drift and model performance.
- Test on representative real-world data before considering deployment.

## 12. Conclusion

The cancellation prediction experiments demonstrate that class imbalance and threshold selection strongly affect model performance.

Logistic Regression achieved a higher Average Precision and ROC-AUC than Random Forest in the current experiment. At the default threshold of 0.50, its cancellation F1-score was 0.23. After selecting a threshold of 0.65 using validation data, its cancellation F1-score was 0.29 on the untouched test set.
However, the model still produces a substantial number of false positives. It should therefore be treated as an experimental model rather than a production-ready cancellation prediction system.
