
# Part A â€” Data Foundation and Statistical Audit

## 1. Dataset Overview

The project uses a synthetic Zomato-style order dataset generated with a
deterministic random seed of 2026.

- Original records: 12,400
- Original columns: 16
- Exact duplicate records: 400
- Records after duplicate removal: 12,000
- Final cleaned records: 11,960
- Final cleaned columns: 16
- Cities: Bengaluru, Delhi, Hyderabad, Mumbai and Pune

The dataset is synthetic and does not represent official Zomato production data.

## 2. Data Cleaning Audit

Cleaning was implemented in `src/cleaning.py` using four ordered stages.

| Stage | Rows | Missing cells |
|---|---:|---:|
| Original dataset | 12,400 | 1,491 |
| 1. Exact duplicate removal | 12,000 | 1,440 |
| 2. String/category standardization | 12,000 | 1,440 |
| 3. Date and currency conversion | 12,000 | 1,440 |
| 4. Invalid record removal | 11,960 | 1,437 |

### Cleaning operations

1. Removed exact duplicate records.
2. Standardized city names, weather and payment-mode categories.
3. Normalized missing weather representations.
4. Parsed the supported timestamp formats explicitly.
5. Converted INR-formatted order values into numeric values.
6. Removed records with invalid item counts and negative distances.
7. Preserved legitimate missing values for subsequent imputation.

### Final validation

- Unique order IDs: verified.
- Item counts: all at least 1.
- Negative distances: 0.
- Duplicate records: 0.
- Invalid timestamps: 0.
- Final city categories: 5.

## 3. Feature Engineering

Implemented in `src/features.py`.

The following features were created:

- `order_hour`
- `order_day`
- `is_weekend`
- `order_month`
- `time_of_day`

Final feature dataset: 11,960 rows and 21 columns.

No missing values were found in the five engineered features.

## 4. Train-Test Split

A stratified 80/20 split was created using:

- Test size: 20%
- Random state: 42
- Stratification target: `cancelled`

| Dataset | Rows | Columns |
|---|---:|---:|
| Training | 9,568 | 21 |
| Testing | 2,392 | 21 |

Cancellation proportions:

- Training: 6.543% cancelled.
- Testing: 6.564% cancelled.

Overlapping order IDs: 0.

Both datasets contain zero duplicate rows.

## 5. IQR Outlier Analysis

Outlier fences were calculated exclusively from the training dataset.

The same training-derived fences were applied to the testing dataset.
No observations were removed during this analysis.

| Feature | Lower fence | Upper fence | Train outliers | Test outliers |
|---|---:|---:|---:|---:|
| Items | -2.50 | 9.50 | 94 | 26 |
| Order value (INR) | -589.00 | 2059.00 | 124 | 30 |
| Distance (km) | -3.06 | 10.78 | 249 | 81 |
| Preparation time (min) | 1.30 | 34.90 | 38 | 9 |
| Rider load | -2.00 | 6.00 | 42 | 13 |
| Delivery time (min) | 15.50 | 90.70 | 168 | 58 |

The original training and testing row counts remained unchanged.

## 6. Missing Value Imputation

Imputation values were learned exclusively from training data.

| Feature | Method | Learned value |
|---|---|---:|
| distance_km | Median | 3.56 |
| prep_time_min | Median | 18.20 |
| rider_load | Median | 2.00 |
| weather | Mode | clear |

The same learned values were applied to both datasets.

| Dataset | Missing values after imputation |
|---|---:|
| Training | 0 |
| Testing | 0 |

Imputed datasets:

- `data/processed/train_orders_imputed.csv`
- `data/processed/test_orders_imputed.csv`

This approach avoids calculating imputation statistics from the test set.

## 7. Statistical Hypothesis Testing

All tests were performed on the imputed training dataset.

Significance level: alpha = 0.05.

### 7.1 Weather and delivery time

Groups:

| Weather | Observations | Mean delivery time | Standard deviation |
|---|---:|---:|---:|
| Clear | 6,759 | 51.523 | 13.856 |
| Rain | 2,053 | 57.469 | 14.232 |

Normality tests:

- Clear Shapiro-Wilk statistic: 0.96597
- Clear p-value: 8.42e-33
- Rain Shapiro-Wilk statistic: 0.97216
- Rain p-value: 1.56e-19

Both groups show evidence against normality.

Welch independent t-test:

- Statistic: -16.6805
- p-value: 4.74e-60

Mann-Whitney U test:

- U statistic: 5,216,525
- p-value: 3.27e-65

Interpretation:

Both tests indicate a statistically significant difference between
clear-weather and rain-weather delivery times. The observed rain-group
mean is approximately 5.946 minutes higher.

### 7.2 City-wise delivery time

| City | Observations | Mean delivery time |
|---|---:|---:|
| Bengaluru | 1,892 | 54.114 |
| Delhi | 1,862 | 53.734 |
| Hyderabad | 1,733 | 53.510 |
| Mumbai | 2,119 | 54.000 |
| Pune | 1,962 | 54.169 |

One-way ANOVA:

- F statistic: 0.6622
- p-value: 0.6182

Kruskal-Wallis:

- H statistic: 2.9936
- p-value: 0.5589

Interpretation:

Neither test provides sufficient evidence of a statistically significant
difference in delivery times across the five cities at the 5% level.

### 7.3 Payment mode and cancellation

Chi-square test of independence:

- Chi-square statistic: 182.2249
- Degrees of freedom: 3
- p-value: 2.92e-39

Observed frequency table:

| Payment mode | Not cancelled | Cancelled |
|---|---:|---:|
| Card | 1,841 | 96 |
| COD | 1,574 | 247 |
| UPI | 4,653 | 245 |
| Wallet | 874 | 38 |

Interpretation:

There is statistically significant evidence of an association between
payment mode and cancellation status. This association does not establish
that payment mode causes cancellation.

### 7.4 Confidence interval

Mean training delivery time: 53.917 minutes.

95% confidence interval:

- Lower bound: 53.625 minutes
- Upper bound: 54.208 minutes
- Sample size: 9,568

## 8. Type I and Type II Errors

Type I error:

Rejecting a true null hypothesis. For example, concluding that weather
groups have different delivery times when no actual population difference
exists.

Type II error:

Failing to reject a false null hypothesis. For example, concluding that
there is insufficient evidence of city-wise delivery-time differences
when a real population difference exists.

## 9. Reproducibility and Data Leakage Prevention

- Cleaning is implemented as a reusable function.
- Feature engineering is implemented separately.
- The split uses a fixed random state and stratification.
- IQR boundaries are learned from training data only.
- Imputation values are learned from training data only.
- Test data uses the training-derived boundaries and imputation values.
- Original split datasets are preserved separately from imputed datasets.

## 10. Implementation Files

- `src/cleaning.py`
- `src/features.py`
- `src/split_data.py`
- `src/statistical_tests.py`

Processed datasets are stored in `data/processed/`.

## 11. Exploratory Data Analysis

EDA was performed using the imputed training dataset only
(9,568 observations) to avoid test-data leakage.

### 11.1 Numerical Feature Summary

| Metric | Order value (INR) | Distance (km) | Delivery time (min) |
|---|---:|---:|---:|
| Mean | 1017.11 | 4.15 | 53.92 |
| Standard deviation | 2708.49 | 2.71 | 14.56 |
| Minimum | 60.00 | 0.40 | 19.20 |
| Median | 712.00 | 3.56 | 52.10 |
| Maximum | 39937.00 | 18.00 | 127.10 |

### 11.2 Skewness and Log Transformation

The log1p transformation was evaluated on non-negative numerical
features. Skewness was compared before and after transformation.

| Feature | Original skewness | Log1p skewness |
|---|---:|---:|
| Order value | 10.5778 | 0.6741 |
| Distance | 1.3070 | -0.0410 |
| Preparation time | 0.1111 | -0.9414 |
| Rider load | 0.7053 | -0.4521 |
| Delivery time | 0.7173 | -0.0730 |

Interpretation:

- Order value showed substantial reduction in positive skewness.
- Distance became approximately symmetric.
- Rider load and delivery time also showed reduced absolute skewness.
- Preparation time became more negatively skewed after transformation.
- Therefore, log transformation should be selected feature-wise rather
  than applied automatically to every numerical feature.

### 11.3 Top Three Numerical Correlations

Pearson correlation coefficients:

| Feature 1 | Feature 2 | Correlation |
|---|---|---:|
| Distance | Delivery time | 0.7820 |
| Preparation time | Delivery time | 0.3703 |
| Rider load | Delivery time | 0.1915 |

Interpretation:

Distance has the strongest positive linear association with delivery
time among these numerical features. Preparation time also has a
positive association, while rider load has a comparatively weaker
association.

These are associations and should not be interpreted as proof of
causation.

### 11.4 City-wise Numerical Matrix

A NumPy matrix was generated using city-wise means.

- Matrix dimensions: 5 Ã— 3
- Rows: Bengaluru, Delhi, Hyderabad, Mumbai, Pune
- Columns: Order value, distance and delivery time
- All values finite: True

The Pandas and NumPy calculations were also compared independently.
The maximum absolute difference was approximately 7.11e-15,
and `np.allclose()` returned True.

### 11.5 Four-Dimensional Data Quality Audit

The final EDA was performed exclusively on the imputed training dataset
containing 9,568 rows and 21 columns.

| Quality dimension | Result |
|---|---:|
| Rows | 9,568 |
| Columns | 21 |
| Missing cells after imputation | 0 |
| Duplicate rows | 0 |
| Unique cities | 5 |
| Unique restaurants | 240 |

A column-level quality table was generated with data type, missing count,
missing percentage and unique-value count for every column.

Output: `docs/partA_data_quality.csv`

### 11.6 EDA Visualizations

The following visualizations were generated using training data only:

1. `docs/partA_delivery_time_distribution.png`
2. `docs/partA_order_value_distribution.png`
3. `docs/partA_city_delivery_time.png`
4. `docs/partA_correlation_matrix.png`

### 11.7 EDA Conclusion

Distance has the strongest positive correlation with delivery time
(r = 0.7820), followed by preparation time (r = 0.3703) and rider load
(r = 0.1915).

Log transformation substantially reduced order-value and distance
skewness. Preparation time became more negatively skewed, so
transformation should be considered feature-wise.

All EDA calculations used training data only to avoid test-data leakage.
