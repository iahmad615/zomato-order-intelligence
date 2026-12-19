# Zomato Order Intelligence — Exploratory Data Analysis

## 1. Overview

This report summarizes the Exploratory Data Analysis (EDA) performed for the Zomato Order Intelligence capstone project.

The project uses a synthetic food-delivery dataset generated with a deterministic random seed of 2026. The findings do not represent actual Zomato production data.

## 2. Dataset Overview

- Original records: 12,400
- Original columns: 16
- Exact duplicate rows: 400
- Raw missing cells: 1,491
- Records after duplicate removal: 12,000
- Final cleaned records: 11,960
- Final feature columns: 21

Five standardized cities:
- Bengaluru
- Delhi
- Hyderabad
- Mumbai
- Pune

## 3. Data Quality Findings

Initial data-quality issues included:

- Missing distance, preparation time, rider load and weather values.
- 400 exact duplicate records.
- 15 negative-distance records.
- 25 zero-item records.
- Inconsistent city and categorical values.

Cleaning and validation are documented in `reports/partA_data_audit.md`.

## 4. Train-Test Data

The cleaned dataset was split using stratified sampling:

| Dataset | Rows | Columns |
|---|---:|---:|
| Training | 9,568 | 21 |
| Testing | 2,392 | 21 |

Imputation statistics were learned from training data and applied to both datasets.

The final imputed datasets contain zero missing cells and zero duplicate rows.

## 5. Numerical Descriptive Statistics

EDA was performed exclusively on the imputed training dataset.

| Metric | Order value (INR) | Distance (km) | Delivery time (min) |
|---|---:|---:|---:|
| Mean | 1,017.11 | 4.15 | 53.92 |
| Standard deviation | 2,708.49 | 2.71 | 14.56 |
| Minimum | 60.00 | 0.40 | 19.20 |
| Median | 712.00 | 3.56 | 52.10 |
| Maximum | 39,937.00 | 18.00 | 127.10 |

## 6. Skewness Analysis

The log1p transformation was evaluated to understand changes in feature distributions.

| Feature | Original skewness | Log1p skewness |
|---|---:|---:|
| Order value | 10.5778 | 0.6741 |
| Distance | 1.3070 | -0.0410 |
| Preparation time | 0.1111 | -0.9414 |
| Rider load | 0.7053 | -0.4521 |
| Delivery time | 0.7173 | -0.0730 |

Order value and distance showed substantial reductions in skewness. Preparation time became more negatively skewed, demonstrating why transformations should be evaluated feature-wise.

## 7. Correlation Analysis

Top three numerical Pearson correlations:

| Feature pair | Correlation |
|---|---:|
| Distance and delivery time | 0.7820 |
| Preparation time and delivery time | 0.3703 |
| Rider load and delivery time | 0.1915 |

Distance showed the strongest positive linear association with delivery time.

These relationships are associations, not proof of causation.

## 8. City-wise Numerical Analysis

A NumPy matrix was generated from city-wise average values.

- Dimensions: 5 × 3
- Rows: Five standardized cities
- Columns: Order value, distance and delivery time
- All values finite: True

Pandas and NumPy calculations were independently compared. The maximum absolute difference was approximately 7.11e-15, and `np.allclose()` returned True.

## 9. Data Quality Audit

The final training dataset contains:

| Metric | Result |
|---|---:|
| Rows | 9,568 |
| Columns | 21 |
| Missing cells | 0 |
| Duplicate rows | 0 |
| Unique cities | 5 |
| Unique restaurants | 240 |

A column-level data-quality report is available at `docs/partA_data_quality.csv`.

## 10. Visualizations

The following training-data visualizations were generated:

1. `partA_delivery_time_distribution.png`
2. `partA_order_value_distribution.png`
3. `partA_city_delivery_time.png`
4. `partA_correlation_matrix.png`

All images are stored in the `docs/` directory.

## 11. Conclusion

The EDA identified important data-quality issues and examined numerical distributions, skewness, correlations and city-wise patterns.

Distance had the strongest positive correlation with delivery time. Log transformation reduced skewness for several numerical features, although its effect varied across columns.

All final EDA calculations used training data only to prevent test-data leakage.

For the complete statistical audit, cleaning details and hypothesis tests, refer to `reports/partA_data_audit.md`.