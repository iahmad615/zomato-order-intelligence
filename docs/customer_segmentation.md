# Customer Segmentation — Model Documentation

## 1. Project Overview

This module groups customers into behavioural segments using K-Means clustering. The goal is to identify groups with similar ordering patterns, average spending, promotional preferences, and late-night ordering behaviour.

The project uses synthetic data generated for the Zomato Order Intelligence capstone. It does not use actual Zomato customer records.

## 2. Dataset

- Source: `data/customers.csv`
- Total customers: 1,800
- Total columns: 6
- Missing values in required fields: 0
- Duplicate customer IDs: 0

The separate `interactions.csv` ratings panel was not joined because its `user_id` values do not represent the customer IDs in `customers.csv`.

## 3. Features Used

Four numerical features were selected:

| Feature | Description |
|---|---|
| `monthly_orders` | Average monthly order frequency |
| `avg_order_value_inr` | Average order value in INR |
| `promo_share` | Share of orders using promotions |
| `late_night_share` | Share of orders placed late at night |

`customer_id` was excluded because it is an identifier. `city` was excluded from clustering and retained for post-clustering profiling.

## 4. Preprocessing

- Validated required columns, data types, missing values, and duplicate customer IDs.
- Applied `StandardScaler` to standardize the four numerical features.
- Used the scaled features as input to K-Means.

## 5. Clustering Method

Algorithm: K-Means

- Random state: 42
- Initializations: 20
- Candidate cluster counts: 2 through 8
- Final selected cluster count: 3

The selection considered inertia, silhouette scores, and the interpretability of customer profiles.

## 6. Cluster Evaluation

| K | Inertia | Silhouette Score |
|---:|---:|---:|
| 2 | 3587.04 | 0.5319 |
| 3 | 900.64 | 0.7057 |
| 4 | 811.79 | 0.4637 |
| 5 | 741.75 | 0.2998 |
| 6 | 702.04 | 0.2884 |
| 7 | 667.21 | 0.2832 |
| 8 | 631.80 | 0.1824 |

K=3 achieved the highest silhouette score (0.7057) among the evaluated options. The substantial inertia reduction from K=2 to K=3 also supported this choice.

## 7. Customer Segment Profiles

### Cluster 0 — Premium, Late-Night Customers

- Customers: 338 (18.78%)
- Average monthly orders: 5.08
- Average order value: ₹647.27
- Average promotion share: 0.15
- Average late-night share: 0.40

This group has the highest average order value and late-night ordering share.

### Cluster 1 — Budget, Lower-Frequency Customers

- Customers: 842 (46.78%)
- Average monthly orders: 3.06
- Average order value: ₹280.62
- Average promotion share: 0.10
- Average late-night share: 0.05

This is the largest group, with the lowest average order frequency and order value.

### Cluster 2 — Frequent, Promotion-Oriented Customers

- Customers: 620 (34.44%)
- Average monthly orders: 9.01
- Average order value: ₹421.31
- Average promotion share: 0.45
- Average late-night share: 0.10

This group has the highest order frequency and promotion share.

## 8. City Distribution

City-wise percentages were calculated separately for each cluster.

The distribution is broadly similar across cities, suggesting that the selected segments are primarily differentiated by the behavioural features rather than city.

City was used for profiling only, not as a clustering feature.

## 9. Saved Outputs

- `data/processed/segmentation_evaluation.csv`
- `data/processed/customer_segments.csv`
- `data/processed/customer_segment_profiles.csv`
- `data/processed/customer_segment_city_distribution.csv`
- `docs/customer_segmentation_elbow.png`
- `docs/customer_segmentation_silhouette.png`
- `models/customer_segmentation.joblib`

## 10. Model Persistence and Verification

The trained artifact stores:

- StandardScaler
- Fitted K-Means model
- Feature column names
- Selected cluster count
- Random state

The saved artifact was successfully loaded using Joblib. A prediction test on five sample customers returned five valid cluster assignments.

## 11. Limitations and Responsible Use

- The dataset is synthetic and does not represent actual Zomato customers.
- Cluster labels are arbitrary identifiers, not rankings.
- Segment descriptions are interpretations of the observed synthetic feature averages.
- Clustering identifies patterns; it does not establish causes or predict future customer behaviour.
- The model should be re-evaluated on representative real-world data before any business deployment.
- Customer segmentation should support analysis, not be used as the sole basis for consequential decisions about individuals.

## 12. Conclusion

The customer segmentation experiment successfully grouped 1,800 synthetic customers into three interpretable behavioural segments.

K=3 achieved a silhouette score of 0.7057. The fitted scaler and K-Means model were saved and successfully tested through reload and sample prediction.

The module provides a reproducible foundation for further customer analytics within the Zomato Order Intelligence project.
