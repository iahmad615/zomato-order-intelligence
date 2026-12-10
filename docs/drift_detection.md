
# Data Drift Detection

## 1. Project Overview

This module monitors changes in order data by comparing a reference dataset with a more recent dataset.

The objective is to identify statistically significant changes in input feature distributions that may require further investigation.

The implementation uses statistical hypothesis tests and multiple-testing correction.

## 2. Dataset

Source: `data/processed/clean_orders.csv`

- Total records: 11,975
- Total columns: 21
- Missing values: 0
- Reference dataset: 9,580 records (80%)
- Current dataset: 2,395 records (20%)

Records are sorted chronologically using `order_ts` before splitting.

Reference period:
2026-01-01 to 2026-04-07

Current period:
2026-04-07 to 2026-04-30

## 3. Features Monitored

A total of 14 features are monitored.

### Numerical Features

- order_value_inr
- distance_km
- prep_time_min
- rider_load

### Categorical Features

- items
- city
- weather
- payment_mode
- promo_used
- order_hour
- order_day
- is_weekend
- order_month
- time_of_day

Identifiers and target-related columns are excluded from feature drift analysis.

## 4. Statistical Methods

### Kolmogorov-Smirnov Test

The two-sample KS test compares numerical feature distributions between reference and current datasets.

### Chi-Square Test

The Chi-Square test of homogeneity compares categorical feature distributions between the two datasets.

### Multiple Testing Correction

Benjamini-Hochberg correction is applied to the resulting p-values to control the false discovery rate.

Significance threshold:

- Alpha: 0.05
- Adjusted p-value below 0.05: Drift detected
- Adjusted p-value at or above 0.05: No statistically significant drift detected

## 5. Drift Detection Results

Total features evaluated: 14

- Drifted features: 3
- Stable features: 11

### Features With Detected Drift

| Feature | Statistical Test |
|---|---|
| order_month | Chi-Square |
| order_day | Chi-Square |
| is_weekend | Chi-Square |

### Features Without Detected Drift

- distance_km
- prep_time_min
- weather
- city
- items
- payment_mode
- time_of_day
- order_value_inr
- rider_load
- promo_used
- order_hour

## 6. Temporal Distribution Analysis

The current dataset contains only April records, whereas the reference dataset contains January, February, March and part of April.

April order share:

- Reference dataset: 6.2%
- Current dataset: 100%

Weekend order share:

- Reference dataset: 29.4%
- Current dataset: 24.6%

These differences indicate temporal and calendar-related distribution changes.

The detected drift in order_month, order_day and is_weekend should therefore be interpreted in the context of the chronological split.

## 7. Output Artifact

Generated report:

`data/processed/drift_report.csv`

The report includes:

- Feature name
- Feature type
- Statistical test
- Test statistic
- Original p-value
- Adjusted p-value
- Drift detection status

## 8. Implementation

Source file:

`src/drift.py`

Required libraries:

- pandas
- NumPy
- SciPy

Run the module:

`python src/drift.py`

Syntax validation:

`python -m py_compile src/drift.py`

## 9. Limitations

- The dataset is synthetic and does not represent actual Zomato production traffic.
- The chronological split is a retrospective comparison, not a live monitoring experiment.
- Calendar-related features can naturally change over time.
- Statistical significance does not necessarily indicate practical importance or model degradation.
- The current implementation monitors input distributions and does not directly measure model performance.
- A very small p-value may be displayed as zero because of numerical underflow.
- Further investigation is required before taking model retraining or deployment decisions.

## 10. Conclusion

The data drift detection module successfully evaluated 14 features using statistical tests and Benjamini-Hochberg correction.

Three features showed statistically significant distribution changes, while eleven features remained statistically stable.

The module generates a CSV report that can support future model monitoring and investigation workflows.
