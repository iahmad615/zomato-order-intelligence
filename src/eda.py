import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt

# Project root folder
BASE_DIR = Path(__file__).resolve().parent.parent

# Load orders dataset
orders_path = BASE_DIR / "data" / "orders.csv"

orders = pd.read_csv(orders_path)

# Display basic information
print("\n========== DATASET SHAPE ==========")
print(orders.shape)

print("\n========== FIRST 5 ROWS ==========")
print(orders.head())

print("\n========== DATASET INFORMATION ==========")
print(orders.info())

print("\n========== COLUMN NAMES ==========")
print(orders.columns.tolist())
print("\n========== MISSING VALUES ==========")
print(orders.isnull().sum())
print("\n========== MISSING VALUE PERCENTAGE ==========")

missing_percentage = (
    orders.isnull().sum() / len(orders)
) * 100

print(missing_percentage.round(2))
print("\n========== DUPLICATE ANALYSIS ==========")

total_duplicates = orders.duplicated().sum()

print("Total Duplicate Rows:", total_duplicates)

print("\n========== DUPLICATE ORDER IDs ==========")

duplicate_order_ids = orders["order_id"].duplicated().sum()

print("Duplicate Order IDs:", duplicate_order_ids)
print("\n========== STATISTICAL SUMMARY ==========")

print(orders.describe())
print("\n========== CANCELLATION ANALYSIS ==========")

print(orders["cancelled"].value_counts())

print("\n========== CANCELLATION PERCENTAGE ==========")

print(
    (orders["cancelled"].value_counts(normalize=True) * 100).round(2)
)
print("\n========== DELIVERY TIME ANALYSIS ==========")

print("Average Delivery Time:",
      orders["delivery_time_min"].mean().round(2))

print("Median Delivery Time:",
      orders["delivery_time_min"].median())

print("Minimum Delivery Time:",
      orders["delivery_time_min"].min())

print("Maximum Delivery Time:",
      orders["delivery_time_min"].max())
      
print("\n========== ORDER VALUE DATA QUALITY ==========")

print("Column Data Type:")
print(orders["order_value_inr"].dtype)

print("\nFirst 15 Order Values:")
print(orders["order_value_inr"].head(15).tolist())

print("\nNumber of INR Values:")
print(
    orders["order_value_inr"]
    .astype(str)
    .str.contains("INR", case=False)
    .sum()
)   
print("\n========== COMMA VALUE ANALYSIS ==========")

comma_values = (
    orders["order_value_inr"]
    .astype(str)
    .str.contains(",", regex=False)
    .sum()
)

print("Values Containing Commas:", comma_values)
print("\n========== ORDER VALUE SAMPLE ==========")

print(
    orders.loc[
        orders["order_value_inr"].astype(str).str.contains("INR|,", case=False, regex=True),
        "order_value_inr"
    ].head(20).to_string(index=False)
)
print("\n========== ORDER VALUE CLEANING PREVIEW ==========")

cleaned_order_value = (
    orders["order_value_inr"]
    .astype(str)
    .str.replace("INR", "", regex=False)
    .str.replace(",", "", regex=False)
    .str.strip()
)

numeric_order_value = pd.to_numeric(
    cleaned_order_value,
    errors="coerce"
)

print("Original Values:")
print(orders["order_value_inr"].head(10).tolist())

print("\nCleaned Values:")
print(numeric_order_value.head(10).tolist())

print("\nValues That Could Not Be Converted:")
print(numeric_order_value.isna().sum())
print("\n========== CLEANED ORDER VALUE ANALYSIS ==========")

print("Average Order Value:",
      numeric_order_value.mean().round(2))

print("Median Order Value:",
      numeric_order_value.median())

print("Minimum Order Value:",
      numeric_order_value.min())

print("Maximum Order Value:",
      numeric_order_value.max())
print("\n========== ORDER VALUE OUTLIER ANALYSIS ==========")

Q1 = numeric_order_value.quantile(0.25)
Q3 = numeric_order_value.quantile(0.75)

IQR = Q3 - Q1

lower_limit = Q1 - (1.5 * IQR)
upper_limit = Q3 + (1.5 * IQR)

outliers = numeric_order_value[
    (numeric_order_value < lower_limit) |
    (numeric_order_value > upper_limit)
]

print("Q1:", Q1)
print("Q3:", Q3)
print("IQR:", IQR)

print("Lower Limit:", lower_limit)
print("Upper Limit:", upper_limit)

print("Total Outliers:", len(outliers))
print("\n========== TOP 15 ORDER VALUE OUTLIERS ==========")

print(
    outliers.sort_values(ascending=False)
    .head(15)
    .to_string(index=False)
)
print("\n========== OUTLIER ORDER DETAILS ==========")

outlier_details = orders.loc[
    outliers.index,
    [
        "order_id",
        "city",
        "items",
        "order_value_inr",
        "delivery_time_min",
        "cancelled"
    ]
].copy()

outlier_details["cleaned_order_value"] = numeric_order_value.loc[
    outliers.index
]

print(
    outlier_details
    .sort_values("cleaned_order_value", ascending=False)
    .head(10)
    .to_string(index=False)
)
print("\n========== ITEMS VS ORDER VALUE ANALYSIS ==========")

orders["cleaned_order_value"] = numeric_order_value

print(
    orders.groupby(
        pd.cut(
            orders["items"],
            bins=[0, 5, 10, 20, 50],
            labels=["1-5", "6-10", "11-20", "21-50"]
        ), observed=False
    )["cleaned_order_value"]
    .agg(["count", "mean", "median", "max"])
    .round(2)
)
print("\n========== CITY WISE ORDER ANALYSIS ==========")

city_analysis = orders.groupby("city").agg(
    total_orders=("order_id", "count"),
    average_order_value=("cleaned_order_value", "mean"),
    average_delivery_time=("delivery_time_min", "mean"),
    cancellation_rate=("cancelled", "mean")
)

city_analysis["cancellation_rate"] *= 100

print(city_analysis.round(2).sort_values(
    "total_orders", ascending=False
))
print("\n========== CITY NAME NORMALIZATION PREVIEW ==========")

orders["city_clean"] = (
    orders["city"]
    .astype(str)
    .str.strip()
    .str.lower()
    .replace({
        "bangalore": "bengaluru"
    })
    .str.title()
)

print("Original City Names:")
print(orders["city"].nunique())

print("\nCleaned City Names:")
print(orders["city_clean"].nunique())

print("\nCleaned City List:")
print(sorted(orders["city_clean"].unique()))
print("\n========== CLEANED CITY WISE ANALYSIS ==========")

cleaned_city_analysis = orders.groupby("city_clean").agg(
    total_orders=("order_id", "count"),
    average_order_value=("cleaned_order_value", "mean"),
    average_delivery_time=("delivery_time_min", "mean"),
    cancellation_rate=("cancelled", "mean")
)

cleaned_city_analysis["cancellation_rate"] *= 100

print(cleaned_city_analysis.round(2))
print("\n========== PAYMENT MODE ANALYSIS ==========")

payment_analysis = orders.groupby("payment_mode").agg(
    total_orders=("order_id", "count"),
    average_order_value=("cleaned_order_value", "mean"),
    cancellation_rate=("cancelled", "mean")
)

payment_analysis["cancellation_rate"] *= 100

print(payment_analysis.round(2))
print("\n========== WEATHER ANALYSIS ==========")

weather_analysis = orders.groupby("weather").agg(
    total_orders=("order_id", "count"),
    average_delivery_time=("delivery_time_min", "mean"),
    cancellation_rate=("cancelled", "mean")
)

weather_analysis["cancellation_rate"] *= 100

print(weather_analysis.round(2))
print("\n========== PROMO USAGE ANALYSIS ==========")

promo_analysis = orders.groupby("promo_used").agg(
    total_orders=("order_id", "count"),
    average_order_value=("cleaned_order_value", "mean"),
    average_delivery_time=("delivery_time_min", "mean"),
    cancellation_rate=("cancelled", "mean")
)

promo_analysis["cancellation_rate"] *= 100

print(promo_analysis.round(2))
print("\n========== REFUND ANALYSIS ==========")

refund_analysis = orders.groupby("refund_issued").agg(
    total_orders=("order_id", "count"),
    average_order_value=("cleaned_order_value", "mean"),
    cancellation_rate=("cancelled", "mean")
)

refund_analysis["cancellation_rate"] *= 100

print(refund_analysis.round(2))

print("\n========== REFUND VS CANCELLATION ==========")

print(
    pd.crosstab(
        orders["cancelled"],
        orders["refund_issued"],
        normalize="index"
    ).round(3) * 100
)
print("\n========== CATEGORY VALUE CHECK ==========")

categorical_columns = [
    "city",
    "weather",
    "payment_mode",
    "promo_used",
    "cancelled",
    "refund_issued"
]

for column in categorical_columns:
    print(f"\n{column.upper()} UNIQUE VALUES:")
    print(orders[column].value_counts(dropna=False))
print("\n========== CITY WISE ORDER COUNT GRAPH ==========")

city_counts = orders["city_clean"].value_counts().sort_values(ascending=False)

plt.figure(figsize=(9, 5))

city_counts.plot(kind="bar")

plt.title("City-wise Order Count")
plt.xlabel("City")
plt.ylabel("Number of Orders")

plt.xticks(rotation=0)

plt.tight_layout()

plt.savefig(BASE_DIR / "docs" / "city_wise_order_count.png")


print("\n========== ORDER VALUE DISTRIBUTION GRAPH ==========")

plt.figure(figsize=(9, 5))

plt.hist(numeric_order_value, bins=40)

plt.title("Order Value Distribution")
plt.xlabel("Order Value (INR)")
plt.ylabel("Number of Orders")

plt.tight_layout()

plt.savefig(BASE_DIR / "docs" / "order_value_distribution.png")


print("\n========== DELIVERY TIME DISTRIBUTION GRAPH ==========")

plt.figure(figsize=(9, 5))

plt.hist(orders["delivery_time_min"], bins=40)

plt.title("Delivery Time Distribution")
plt.xlabel("Delivery Time (Minutes)")
plt.ylabel("Number of Orders")

plt.tight_layout()

plt.savefig(BASE_DIR / "docs" / "delivery_time_distribution.png")


print("\n========== PAYMENT MODE DISTRIBUTION GRAPH ==========")

payment_counts = orders["payment_mode"].value_counts()

plt.figure(figsize=(9, 5))

payment_counts.plot(kind="bar")

plt.title("Payment Mode Distribution")
plt.xlabel("Payment Mode")
plt.ylabel("Number of Orders")

plt.xticks(rotation=0)

plt.tight_layout()

plt.savefig(BASE_DIR / "docs" / "payment_mode_distribution.png")


print("\n========== PAYMENT MODE VS CANCELLATION GRAPH ==========")

cancellation_by_payment = orders.groupby(
    "payment_mode"
)["cancelled"].mean() * 100

plt.figure(figsize=(9, 5))

cancellation_by_payment.plot(kind="bar")

plt.title("Cancellation Rate by Payment Mode")
plt.xlabel("Payment Mode")
plt.ylabel("Cancellation Rate (%)")

plt.xticks(rotation=0)

plt.tight_layout()

plt.savefig(BASE_DIR / "docs" / "cancellation_by_payment.png")


print("\n========== WEATHER VS DELIVERY TIME GRAPH ==========")

weather_delivery = orders.groupby("weather")[
    "delivery_time_min"
].mean()

plt.figure(figsize=(9, 5))

weather_delivery.plot(kind="bar")

plt.title("Average Delivery Time by Weather")
plt.xlabel("Weather Condition")
plt.ylabel("Average Delivery Time (Minutes)")

plt.xticks(rotation=0)

plt.tight_layout()

plt.savefig(BASE_DIR / "docs" / "weather_vs_delivery_time.png")


print("\n========== WEATHER VS CANCELLATION GRAPH ==========")

weather_cancellation = orders.groupby("weather")[
    "cancelled"
].mean() * 100

plt.figure(figsize=(9, 5))

weather_cancellation.plot(kind="bar")

plt.title("Cancellation Rate by Weather")
plt.xlabel("Weather Condition")
plt.ylabel("Cancellation Rate (%)")

plt.xticks(rotation=0)

plt.tight_layout()

plt.savefig(BASE_DIR / "docs" / "weather_vs_cancellation.png")


print("\n========== PROMO VS CANCELLATION GRAPH ==========")

promo_cancellation = orders.groupby("promo_used")[
    "cancelled"
].mean() * 100

plt.figure(figsize=(9, 5))

promo_cancellation.plot(kind="bar")

plt.title("Cancellation Rate by Promo Usage")
plt.xlabel("Promo Used (0 = No, 1 = Yes)")
plt.ylabel("Cancellation Rate (%)")

plt.xticks(rotation=0)

plt.tight_layout()

plt.savefig(BASE_DIR / "docs" / "promo_vs_cancellation.png")


print("\n========== ITEMS VS ORDER VALUE GRAPH ==========")

plt.figure(figsize=(9, 5))

plt.scatter(
    orders["items"],
    orders["cleaned_order_value"],
    alpha=0.4
)

plt.title("Number of Items vs Order Value")
plt.xlabel("Number of Items")
plt.ylabel("Order Value (INR)")

plt.tight_layout()

plt.savefig(BASE_DIR / "docs" / "items_vs_order_value.png")


print("\n========== ITEMS DATA QUALITY CHECK ==========")

print("Minimum Items:", orders["items"].min())
print("Maximum Items:", orders["items"].max())

invalid_items = orders[
    ~orders["items"].between(1, 50)
]

print("\nInvalid Items Count:", len(invalid_items))

print("\nInvalid Items Details:")

print(
    invalid_items[
        ["order_id", "items", "order_value_inr"]
    ].to_string(index=False)
)
print("\n========== NEGATIVE VALUE CHECK ==========")

numeric_check_columns = [
    "distance_km",
    "prep_time_min",
    "rider_load",
    "delivery_time_min"
]

for column in numeric_check_columns:

    negative_count = (orders[column] < 0).sum()

    print(f"{column}: {negative_count} negative values")
print("\n========== NEGATIVE DISTANCE DETAILS ==========")

negative_distance = orders[
    orders["distance_km"] < 0
]

print(
    negative_distance[
        [
            "order_id",
            "city",
            "distance_km",
            "delivery_time_min",
            "cancelled"
        ]
    ].to_string(index=False)
)
print("\n========== DUPLICATE ORDER ID DETAILS ==========")

duplicate_orders = orders[
    orders["order_id"].duplicated(keep=False)
]

print("Duplicate Records:", len(duplicate_orders))

print(
    duplicate_orders
    .sort_values("order_id")
    .head(20)
    .to_string(index=False)
)
print("\n========== DATE TIME DATA QUALITY CHECK ==========")

print("Original Data Type:")
print(orders["order_ts"].dtype)

parsed_dates = pd.to_datetime(
    orders["order_ts"],
    errors="coerce",
    format="mixed",
    dayfirst=False
)

print("\nInvalid Date Records:")
print(parsed_dates.isna().sum())

print("\nDate Range:")
print("Minimum Date:", parsed_dates.min())
print("Maximum Date:", parsed_dates.max())