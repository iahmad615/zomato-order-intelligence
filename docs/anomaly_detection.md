
# Anomaly Detection — Zomato Order Intelligence

## 1. Overview

This module identifies unusual order patterns using the Isolation Forest algorithm.

The objective is to detect potentially unusual transactions based on order characteristics such as basket size, order value, delivery distance, preparation time, and delivery duration.

The project uses a synthetic Zomato-style dataset. Detected anomalies should be treated as investigation candidates, not confirmed fraud or errors.

## 2. Dataset

- Source: `data/processed/clean_orders.csv`
- Total records: 11,975
- Total features: 21
- Dataset type: Synthetic
- Injected anomalies: 120

The data generator intentionally creates unusual orders with large basket sizes and high order values. Their order IDs are stored in `data/anomaly_truth.csv`.

## 3. Features Used

The model uses 10 numerical features:

- items
- order_value_inr
- distance_km
- prep_time_min
- rider_load
- delivery_time_min
- order_hour
- order_day
- is_weekend
- order_month

Identifiers and target-related columns are excluded from model training.

**Important:** `delivery_time_min` is available only after delivery. Therefore, this implementation is intended for retrospective anomaly analysis, not real-time order-placement detection.

## 4. Algorithm

Isolation Forest is an unsupervised anomaly detection algorithm.

The implementation uses:

- Algorithm: Isolation Forest
- Number of estimators: 200
- Contamination: 0.01
- Random state: 42
- Preprocessing: StandardScaler

The contamination parameter configures the expected proportion of anomalies at approximately 1%.

## 5. Detection Results

The model flagged 120 orders as anomalous.

| Category | Orders |
|---|---:|
| Normal | 11,855 |
| Anomalous | 120 |
| Total | 11,975 |

The flagged orders showed substantially higher average basket sizes and order values.

| Feature | Normal | Anomaly |
|---|---:|---:|
| Average items | 3.57 | 25.22 |
| Average order value | ₹808.14 | ₹21,845.18 |
| Average distance (km) | 4.12 | 6.71 |
| Average preparation time (min) | 18.20 | 19.51 |
| Average delivery time (min) | 53.74 | 67.73 |

These differences indicate that the model identifies unusual order patterns, particularly large baskets and high-value orders.

## 6. Ground-Truth Evaluation

The synthetic generator provides 120 injected anomaly IDs in `data/anomaly_truth.csv`.

The model predictions were compared against these labels across all 11,975 records.

### Confusion Matrix

| | Predicted Normal | Predicted Anomaly |
|---|---:|---:|
| Actual Normal | 11,825 | 30 |
| Actual Anomaly | 30 | 90 |

### Anomaly Class Metrics

| Metric | Score |
|---|---:|
| Precision | 0.75 |
| Recall | 0.75 |
| F1-score | 0.75 |
| Accuracy (overall) | 99.50% |

The model correctly detected 90 out of 120 injected anomalies.

It missed 30 injected anomalies and incorrectly flagged 30 normal orders.

**Evaluation limitation:** This is an in-sample evaluation because the model was fitted and evaluated on the same dataset. These metrics should not be interpreted as independent test performance or production performance.

## 7. Saved Artifacts

- `models/anomaly_detection.joblib`
- `data/processed/anomaly_detection_results.csv`

The model artifact stores the trained pipeline and feature configuration.

The results CSV contains:

- order_id
- anomaly_score
- anomaly_label
- anomaly_flag

A higher anomaly score indicates a more unusual observation.

## 8. Limitations

1. The dataset is synthetic and may not represent real-world order distributions.
2. The contamination parameter is configured rather than independently estimated.
3. Evaluation is performed on the training dataset.
4. The model may flag legitimate high-value orders as anomalies.
5. Delivery time is a post-delivery feature, so this model is not suitable for order-placement-time detection.
6. An anomaly flag does not establish fraud or misconduct.

## 9. Conclusion

The Isolation Forest implementation successfully identifies unusual order patterns in the synthetic dataset.

It detected 90 of the 120 intentionally injected anomalies, achieving an anomaly-class F1-score of 0.75 in the in-sample evaluation.

The module provides a foundation for further anomaly analysis and future evaluation on independent data.
