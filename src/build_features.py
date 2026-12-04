import pandas as pd
from pathlib import Path

# Project root folder
BASE_DIR = Path(__file__).resolve().parent.parent

# Raw dataset path
RAW_DATA_PATH = BASE_DIR / "data" / "orders.csv"

# Load original dataset
orders = pd.read_csv(RAW_DATA_PATH)

# Create a separate working copy
clean_orders = orders.copy()

print("========== DATA CLEANING STARTED ==========")

print("\nOriginal Dataset Shape:")
print(clean_orders.shape)

print("\nWorking Copy Created Successfully!")

print("\nOriginal Dataset Shape:")
print(orders.shape)

print("\nWorking Copy Shape:")
print(clean_orders.shape)
# ==========================================
# STEP 2: REMOVE DUPLICATE RECORDS
# ==========================================

print("\n========== DUPLICATE REMOVAL ==========")

# Count duplicate rows before removal
duplicate_count = clean_orders.duplicated().sum()

print("\nDuplicate Records Before Cleaning:")
print(duplicate_count)

# Remove exact duplicate rows
clean_orders = clean_orders.drop_duplicates()

print("\nDuplicate Records After Cleaning:")
print(clean_orders.duplicated().sum())

print("\nDataset Shape After Duplicate Removal:")
print(clean_orders.shape)
# ==========================================
# STEP 3: MISSING VALUES ANALYSIS
# ==========================================

print("\n========== MISSING VALUES ANALYSIS ==========")

# Count missing values in each column
missing_values = clean_orders.isnull().sum()

print("\nMissing Values in Each Column:")
print(missing_values)

# Calculate missing value percentage
missing_percentage = (
    clean_orders.isnull().sum() / len(clean_orders)
) * 100

print("\nMissing Value Percentage:")
print(missing_percentage.round(2))
# ==========================================
# STEP 4: HANDLE INVALID DISTANCE VALUES
# ==========================================

print("\n========== INVALID DISTANCE CHECK ==========")

# Convert distance column to numeric
clean_orders["distance_km"] = pd.to_numeric(
    clean_orders["distance_km"],
    errors="coerce"
)

# Count negative distance values
negative_distance_count = (
    clean_orders["distance_km"] < 0
).sum()

print("\nNegative Distance Records Before Cleaning:")
print(negative_distance_count)

# Replace negative distances with NaN
clean_orders.loc[
    clean_orders["distance_km"] < 0,
    "distance_km"
] = float("nan")

print("\nNegative Distance Records After Cleaning:")
print((clean_orders["distance_km"] < 0).sum())

print("\nTotal Missing Distance Values Now:")
print(clean_orders["distance_km"].isnull().sum())
# ==========================================
# STEP 5: FILL MISSING VALUES
# ==========================================

print("\n========== FILLING MISSING VALUES ==========")

# Fill numerical columns using median
numerical_columns = [
    "distance_km",
    "prep_time_min",
    "rider_load"
]

for column in numerical_columns:
    median_value = clean_orders[column].median()

    clean_orders[column] = clean_orders[column].fillna(
        median_value
    )

    print(f"{column} filled with median: {median_value}")

# Fill weather using mode
weather_mode = clean_orders["weather"].mode()[0]

clean_orders["weather"] = clean_orders["weather"].fillna(
    weather_mode
)

print(f"\nWeather filled with mode: {weather_mode}")

# Verify missing values
print("\nMissing Values After Filling:")

print(clean_orders.isnull().sum())

print("\nTotal Missing Values:")
print(clean_orders.isnull().sum().sum())
# ==========================================
# STEP 6: CHECK INVALID ITEM VALUES
# ==========================================

print("\n========== INVALID ITEMS CHECK ==========")

# Count zero or negative item values
invalid_items = clean_orders[
    clean_orders["items"] <= 0
]

print("\nInvalid Item Records:")
print(len(invalid_items))

print("\nInvalid Item Details:")

print(
    invalid_items[
        ["order_id", "customer_id", "items",
         "order_value_inr", "cancelled"]
    ]
)

print("\nMinimum Items Value:")
print(clean_orders["items"].min())

print("\nMaximum Items Value:")
print(clean_orders["items"].max())
# ==========================================
# STEP 7: REMOVE INVALID ITEM RECORDS
# ==========================================

print("\n========== REMOVING INVALID ITEMS ==========")

# Count rows before removal
rows_before = len(clean_orders)

# Remove records where items are zero or negative
clean_orders = clean_orders[
    clean_orders["items"] > 0
].copy()

# Count rows after removal
rows_after = len(clean_orders)

print("\nRows Before Cleaning:")
print(rows_before)

print("\nInvalid Records Removed:")
print(rows_before - rows_after)

print("\nRows After Cleaning:")
print(rows_after)

# Verify invalid records
print("\nRemaining Invalid Item Records:")
print((clean_orders["items"] <= 0).sum())
# ==========================================
# STEP 8: STANDARDIZE CITY NAMES
# ==========================================

print("\n========== CITY STANDARDIZATION ==========")

# Show unique cities before cleaning
print("\nUnique Cities Before Cleaning:")
print(clean_orders["city"].nunique())

# Standardize city names
clean_orders["city"] = (
    clean_orders["city"]
    .astype(str)
    .str.strip()
    .str.lower()
    .replace({
        "bangalore": "bengaluru"
    })
    .str.title()
)

# Show unique cities after cleaning
print("\nUnique Cities After Cleaning:")
print(clean_orders["city"].nunique())

print("\nStandardized City Names:")
print(sorted(clean_orders["city"].unique()))

print("\nCity-wise Order Count:")
print(clean_orders["city"].value_counts())
# ==========================================
# STEP 9: STANDARDIZE CATEGORICAL COLUMNS
# ==========================================

print("\n========== CATEGORY STANDARDIZATION ==========")

# Standardize payment mode
clean_orders["payment_mode"] = (
    clean_orders["payment_mode"]
    .astype(str)
    .str.strip()
    .str.lower()
)

# Standardize weather
clean_orders["weather"] = (
    clean_orders["weather"]
    .astype(str)
    .str.strip()
    .str.lower()
)

# Display unique categories
print("\nPayment Modes:")
print(sorted(clean_orders["payment_mode"].unique()))

print("\nWeather Categories:")
print(sorted(clean_orders["weather"].unique()))

# Display category counts
print("\nPayment Mode Counts:")
print(clean_orders["payment_mode"].value_counts())

print("\nWeather Counts:")
print(clean_orders["weather"].value_counts())
# ==========================================
# STEP 10: CLEAN ORDER VALUE
# ==========================================

print("\n========== ORDER VALUE CLEANING ==========")

# Remove INR text, commas and extra spaces
clean_orders["order_value_inr"] = (
    clean_orders["order_value_inr"]
    .astype(str)
    .str.replace("INR", "", regex=False)
    .str.replace(",", "", regex=False)
    .str.strip()
)

# Convert column into numeric format
clean_orders["order_value_inr"] = pd.to_numeric(
    clean_orders["order_value_inr"],
    errors="coerce"
)

print("\nOrder Value Data Type:")
print(clean_orders["order_value_inr"].dtype)

print("\nInvalid Order Values:")
print(clean_orders["order_value_inr"].isnull().sum())

print("\nOrder Value Statistics:")
print(clean_orders["order_value_inr"].describe())
# ==========================================
# STEP 11: CORRECT DATE TIME CONVERSION
# ==========================================

raw_date_strings = clean_orders["order_ts"].astype(str).str.strip()

# Detect DD/MM/YYYY format
day_first_mask = raw_date_strings.str.match(
    r"^\d{2}/\d{2}/\d{4}"
)

# Convert both date formats correctly
clean_orders["order_ts"] = pd.NaT

clean_orders.loc[~day_first_mask, "order_ts"] = pd.to_datetime(
    raw_date_strings[~day_first_mask],
    format="%Y-%m-%d %H:%M",
    errors="coerce"
)

clean_orders.loc[day_first_mask, "order_ts"] = pd.to_datetime(
    raw_date_strings[day_first_mask],
    format="%d/%m/%Y %H:%M",
    errors="coerce"
)

print("\nOrder Timestamp Data Type:")
print(clean_orders["order_ts"].dtype)

print("\nInvalid DateTime Records:")
print(clean_orders["order_ts"].isnull().sum())

print("\nMinimum Order Date:")
print(clean_orders["order_ts"].min())

print("\nMaximum Order Date:")
print(clean_orders["order_ts"].max())
# ==========================================
# STEP 12: BASIC FEATURE ENGINEERING
# ==========================================

print("\n========== FEATURE ENGINEERING ==========")

# Extract order hour
clean_orders["order_hour"] = (
    clean_orders["order_ts"].dt.hour
)

# Extract day of the week
# Monday = 0, Sunday = 6
clean_orders["order_day"] = (
    clean_orders["order_ts"].dt.dayofweek
)

# Identify weekend orders
clean_orders["is_weekend"] = (
    clean_orders["order_day"] >= 5
).astype(int)

print("\nNew Features Created:")
print([
    "order_hour",
    "order_day",
    "is_weekend"
])

print("\nFeature Samples:")

print(
    clean_orders[
        ["order_ts", "order_hour", "order_day", "is_weekend"]
    ].head(10)
)

print("\nWeekend Order Counts:")
print(clean_orders["is_weekend"].value_counts())
# ==========================================
# STEP 13: MONTH AND TIME FEATURES
# ==========================================

print("\n========== MONTH AND TIME FEATURES ==========")

# Extract order month
clean_orders["order_month"] = (
    clean_orders["order_ts"].dt.month
)

# Categorize order time
def categorize_time(hour):

    if 5 <= hour < 12:
        return "Morning"

    elif 12 <= hour < 17:
        return "Afternoon"

    elif 17 <= hour < 21:
        return "Evening"

    else:
        return "Night"


clean_orders["time_of_day"] = (
    clean_orders["order_hour"].apply(categorize_time)
)

print("\nNew Features Created:")
print(["order_month", "time_of_day"])

print("\nFeature Samples:")

print(
    clean_orders[
        ["order_ts", "order_month",
         "order_hour", "time_of_day"]
    ].head(10)
)

print("\nTime of Day Order Counts:")
print(clean_orders["time_of_day"].value_counts())

print("\nMonthly Order Counts:")
print(clean_orders["order_month"].value_counts().sort_index())
# ==========================================
# STEP 14: FINAL DATA QUALITY VALIDATION
# ==========================================

print("\n========== FINAL DATA QUALITY CHECK ==========")

print("\nFinal Dataset Shape:")
print(clean_orders.shape)

print("\nTotal Missing Values:")
print(clean_orders.isnull().sum().sum())

print("\nTotal Duplicate Rows:")
print(clean_orders.duplicated().sum())

print("\nInvalid Items:")
print((clean_orders["items"] <= 0).sum())

print("\nNegative Distances:")
print((clean_orders["distance_km"] < 0).sum())

print("\nInvalid Order Values:")
print((clean_orders["order_value_inr"] <= 0).sum())

print("\nInvalid DateTime Values:")
print(clean_orders["order_ts"].isnull().sum())

print("\nFinal Column Names:")
print(clean_orders.columns.tolist())

print("\n========== VALIDATION COMPLETED ==========")
# ==========================================
# STEP 15: DATE DISTRIBUTION DIAGNOSTIC
# ==========================================

print("\n========== DATE DISTRIBUTION DIAGNOSTIC ==========")

print("\nMinimum Date:")
print(clean_orders["order_ts"].min())

print("\nMaximum Date:")
print(clean_orders["order_ts"].max())

print("\nMonthly Order Count:")
print(
    clean_orders["order_ts"]
    .dt.to_period("M")
    .value_counts()
    .sort_index()
)

print("\nYear Distribution:")
print(clean_orders["order_ts"].dt.year.value_counts())

print("\n========== DATE DIAGNOSTIC COMPLETED ==========")
# ==========================================
# STEP 16: RAW VS CLEAN DATE COMPARISON
# ==========================================

print("\n========== RAW VS CLEAN DATE COMPARISON ==========")

raw_dates = pd.read_csv(RAW_DATA_PATH)

print("\nRAW DATE SAMPLE:")
print(raw_dates["order_ts"].head(15).to_string(index=False))

print("\nCLEAN DATE SAMPLE:")
print(clean_orders["order_ts"].head(15).to_string(index=False))

print("\nRAW DATE FORMAT EXAMPLES:")
print(
    raw_dates["order_ts"]
    .astype(str)
    .str.slice(0, 10)
    .value_counts()
    .head(15)
)

print("\n========== COMPARISON COMPLETED ==========")
# ==========================================
# STEP 18: SAVE PROCESSED DATASET
# ==========================================

PROCESSED_DIR = BASE_DIR / "data" / "processed"

# Create processed folder if it does not exist
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# Output file path
OUTPUT_PATH = PROCESSED_DIR / "clean_orders.csv"

# Save cleaned dataset
clean_orders.to_csv(OUTPUT_PATH, index=False)

print("\n========== DATASET SAVED SUCCESSFULLY ==========")

print("\nSaved File:")
print(OUTPUT_PATH)

print("\nSaved Dataset Shape:")
print(clean_orders.shape)

print("\n========== SAVE COMPLETED ==========")