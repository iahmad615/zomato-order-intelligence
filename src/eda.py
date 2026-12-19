from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
DOCS_DIR = BASE_DIR / "docs"
DOCS_DIR.mkdir(parents=True, exist_ok=True)

# Use training data only to prevent test-data leakage.
orders = pd.read_csv(DATA_DIR / "train_orders_imputed.csv")

print("\n========== TRAINING DATA OVERVIEW ==========")
print("Shape:", orders.shape)
print("Missing cells:", orders.isna().sum().sum())
print("Duplicate rows:", orders.duplicated().sum())

# Descriptive statistics
numeric_columns = [
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "delivery_time_min",
]

print("\n========== DESCRIPTIVE STATISTICS ==========")
summary = orders[numeric_columns].describe().T
print(summary.round(2))

# Skewness before and after log1p
print("\n========== SKEWNESS ANALYSIS ==========")
skew_rows = []

for column in numeric_columns:
    values = orders[column].dropna()
    non_negative = values.clip(lower=0)

    skew_rows.append({
        "feature": column,
        "original_skewness": values.skew(),
        "log1p_skewness": np.log1p(non_negative).skew(),
    })

skew_table = pd.DataFrame(skew_rows).set_index("feature")
print(skew_table.round(4))

# Top three numerical correlations
print("\n========== TOP THREE CORRELATIONS ==========")
correlation = orders[numeric_columns].corr()
pairs = []

for i in range(len(numeric_columns)):
    for j in range(i + 1, len(numeric_columns)):
        pairs.append({
            "feature_1": numeric_columns[i],
            "feature_2": numeric_columns[j],
            "correlation": correlation.iloc[i, j],
        })

top_correlations = (
    pd.DataFrame(pairs)
    .assign(abs_correlation=lambda x: x["correlation"].abs())
    .sort_values("abs_correlation", ascending=False)
    .head(3)
    .drop(columns="abs_correlation")
)

print(top_correlations.to_string(index=False))

# Four-dimensional data quality table
print("\n========== FOUR-DIMENSIONAL DATA QUALITY ==========")

quality_rows = []

for column in orders.columns:
    series = orders[column]

    quality_rows.append({
        "column": column,
        "dtype": str(series.dtype),
        "missing_count": int(series.isna().sum()),
        "missing_percentage": round(
            series.isna().mean() * 100, 2
        ),
        "unique_values": int(series.nunique(dropna=True)),
    })

quality_table = pd.DataFrame(quality_rows)
print(quality_table.to_string(index=False))

quality_table.to_csv(
    DOCS_DIR / "partA_data_quality.csv",
    index=False
)

# City-wise 5 x 3 numerical matrix
print("\n========== CITY-WISE NUMPY MATRIX ==========")

city_matrix = (
    orders.groupby("city")[
        ["order_value_inr", "distance_km", "delivery_time_min"]
    ]
    .mean()
    .sort_index()
    .to_numpy()
)

print(city_matrix)
print("Matrix shape:", city_matrix.shape)
print("All values finite:", np.isfinite(city_matrix).all())

# Pandas and NumPy calculation comparison
print("\n========== PANDAS VS NUMPY ==========")

pandas_means = (
    orders.groupby("city")["delivery_time_min"]
    .mean()
    .sort_index()
)

numpy_means = np.array([
    orders.loc[
        orders["city"] == city, "delivery_time_min"
    ].to_numpy().mean()
    for city in pandas_means.index
])

max_difference = np.max(
    np.abs(pandas_means.to_numpy() - numpy_means)
)

print("Maximum absolute difference:", max_difference)
print("np.allclose:", np.allclose(
    pandas_means.to_numpy(), numpy_means
))

# Graph 1: Delivery time distribution
plt.figure(figsize=(9, 5))
orders["delivery_time_min"].hist(bins=40)
plt.title("Training Data: Delivery Time Distribution")
plt.xlabel("Delivery Time (Minutes)")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig(DOCS_DIR / "partA_delivery_time_distribution.png")
plt.close()

# Graph 2: Order value distribution
plt.figure(figsize=(9, 5))
orders["order_value_inr"].hist(bins=40)
plt.title("Training Data: Order Value Distribution")
plt.xlabel("Order Value (INR)")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig(DOCS_DIR / "partA_order_value_distribution.png")
plt.close()

# Graph 3: City-wise delivery time
city_delivery = orders.groupby("city")["delivery_time_min"].mean()
plt.figure(figsize=(9, 5))
city_delivery.plot(kind="bar")
plt.title("Training Data: Average Delivery Time by City")
plt.xlabel("City")
plt.ylabel("Average Delivery Time (Minutes)")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(DOCS_DIR / "partA_city_delivery_time.png")
plt.close()

# Graph 4: Correlation heatmap
plt.figure(figsize=(8, 6))
plt.imshow(correlation, aspect="auto")
plt.xticks(
    range(len(numeric_columns)),
    numeric_columns,
    rotation=45,
    ha="right"
)
plt.yticks(range(len(numeric_columns)), numeric_columns)
plt.colorbar(label="Pearson Correlation")
plt.title("Training Data: Numerical Correlation Matrix")
plt.tight_layout()
plt.savefig(DOCS_DIR / "partA_correlation_matrix.png")
plt.close()

print("\nEDA completed successfully.")
print("Training rows used:", len(orders))
print("Quality table:", DOCS_DIR / "partA_data_quality.csv")
print("Graphs saved in:", DOCS_DIR)
