Zomato Order Intelligence

Exploratory Data Analysis (EDA)

1. Project Overview

Zomato Order Intelligence is a data analytics and machine learning capstone project focused on understanding food delivery order patterns, identifying data quality issues, and developing intelligent analytical solutions.

This project uses a synthetic dataset generated using Python to simulate food delivery operations.

2. Dataset Overview

The main dataset used for EDA is "orders.csv".

- Total Records: 12,400
- Total Columns: 16
- Unique Order IDs: 12,000
- Duplicate Order IDs: 400
- Data Type: CSV
3. Data Quality Findings

The initial dataset analysis identified several data quality issues:

3.1 Missing Values

Column| Missing Records
distance_km| 493
prep_time_min| 376
rider_load| 376
weather| 246

The remaining columns contain no missing values.

3.2 Duplicate Records

- Exact duplicate rows: 400
- Duplicate order IDs: 400
- Total records: 12,400
- Unique order IDs: 12,000

3.3 Invalid Values

- Zero-item records: 25
- Negative distance records: 15
- Negative preparation times: 0
- Negative delivery times: 0

3.4 Date-Time Validation

- Invalid date records: 0
- Minimum date: 2026-01-01 11:03:00
- Maximum date: 2026-12-04 23:30:00

All date-time records were successfully parsed during validation.
4. Statistical Analysis

4.1 Order Value Analysis

- Average order value: ₹1,021.85
- Median order value: ₹710
- Minimum order value: ₹60
- Maximum order value: ₹39,937
- Potential outliers identified using the IQR method: 163

High-value orders were further investigated. Many contained a large number of items, so they may represent legitimate group orders rather than data errors.

4.2 Delivery Time Analysis

- Average delivery time: 53.86 minutes
- Median delivery time: 52 minutes
- Minimum delivery time: 15.2 minutes
- Maximum delivery time: 146 minutes

4.3 Cancellation and Refund Analysis

- Overall cancellation rate: 6.58%
- Overall refund rate: 7.61%

All cancelled orders in this synthetic dataset were associated with refunds.

These findings describe the generated dataset and do not represent actual Zomato business statistics.
5. City, Payment and Weather Analysis

5.1 City Analysis

The original dataset contained 21 different city name variations due to inconsistent capitalization, spacing and naming.

After normalization, five standard city names were identified:

- Bengaluru
- Delhi
- Hyderabad
- Mumbai
- Pune

5.2 Payment Mode Analysis

Payment Mode| Orders| Cancellation Rate
Card| 2,490| 4.98%
COD| 2,379| 13.58%
UPI| 6,363| 5.06%
Wallet| 1,168| 4.02%

COD had the highest cancellation rate among the payment modes.

5.3 Weather Analysis

Weather| Orders| Avg Delivery Time| Cancellation Rate
Clear| 8,535| 51.45 min| 6.01%
Heavy Rain| 971| 65.52 min| 14.62%
Rain| 2,648| 57.30 min| 5.66%

Heavy rain orders showed higher average delivery times and cancellation rates.

These are observed associations in synthetic data and should not be interpreted as proof of causation.
6. Promo Code Analysis

Promo Used| Orders| Average Order Value| Cancellation Rate
No (0)| 8,684| ₹991.77| 7.57%
Yes (1)| 3,716| ₹1,092.15| 4.28%

Orders with promotional offers showed a higher average order value and a lower cancellation rate in this synthetic dataset.

This observation does not establish that promotions caused these differences.

7. Key EDA Insights

The exploratory analysis revealed the following findings:

1. The dataset contains 12,400 records and 16 columns.
2. There are 400 extra duplicate records.
3. Missing values were found in distance, preparation time, rider load and weather.
4. Twenty-five records contain zero items.
5. Fifteen records contain negative distance values.
6. Order value contains potential outliers that require further investigation.
7. COD orders have a higher cancellation rate than other payment modes.
8. Heavy rain is associated with longer delivery times in the dataset.
9. City names require standardization.
10. All date-time records passed the initial validation check.
8. Conclusion

The exploratory data analysis provided a detailed understanding of the synthetic food delivery dataset.

It identified important data quality issues, including duplicate records, missing values, invalid distances, zero-item orders and inconsistent city names.

The analysis also highlighted useful patterns related to order value, delivery time, cancellation rates, payment methods, weather conditions and promotional offers.

The findings will help guide the next stages of the Zomato Order Intelligence project.

9. Next Steps

The following tasks will be performed in the next development phase:

1. Remove duplicate records from a separate working dataset.
2. Handle missing and invalid values.
3. Standardize date-time and categorical columns.
4. Investigate and handle potential outliers.
5. Perform feature engineering.
6. Prepare clean data for machine learning models.

---

Project: Zomato Order Intelligence

Phase: Day 1 – Exploratory Data Analysis

Status: EDA Completed
