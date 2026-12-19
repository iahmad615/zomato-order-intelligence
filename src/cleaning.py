import pandas as pd


def clean_orders(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean raw order data in four ordered stages.
    Missing values are preserved for train-only imputation.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    required_columns = {
        "order_id", "customer_id", "restaurant_id", "order_ts",
        "city", "items", "order_value_inr", "distance_km",
        "prep_time_min", "rider_load", "weather", "payment_mode",
        "promo_used", "delivery_time_min", "cancelled", "refund_issued",
    }

    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    clean = df.copy()

    def audit(stage):
        print(f"\n========== {stage} ==========")
        print("Rows:", len(clean))
        print("Missing cells:", int(clean.isna().sum().sum()))

    # STEP 1: Exact duplicate removal
    clean = clean.drop_duplicates().copy()
    audit("STEP 1: EXACT DUPLICATE REMOVAL")

    # STEP 2: String and category standardization
    for column in ["city", "weather", "payment_mode"]:
        clean[column] = clean[column].astype("string").str.strip()

    clean["city"] = (
        clean["city"].str.lower()
        .replace({"bangalore": "bengaluru"})
        .str.title()
    )

    clean["weather"] = clean["weather"].str.lower()
    clean["payment_mode"] = clean["payment_mode"].str.lower()

    clean["weather"] = clean["weather"].replace(
        ["", "na", "n/a", "null", "none"],
        pd.NA
    )

    audit("STEP 2: STRING AND CATEGORY STANDARDIZATION")

    # STEP 3: Date and currency conversion
    raw_dates = clean["order_ts"].astype("string").str.strip()

    day_first = raw_dates.str.match(
        r"^\d{2}/\d{2}/\d{4}",
        na=False
    )

    clean["order_ts"] = pd.NaT

    clean.loc[~day_first, "order_ts"] = pd.to_datetime(
        raw_dates[~day_first],
        format="%Y-%m-%d %H:%M",
        errors="coerce"
    )

    clean.loc[day_first, "order_ts"] = pd.to_datetime(
        raw_dates[day_first],
        format="%d/%m/%Y %H:%M",
        errors="coerce"
    )

    clean["order_value_inr"] = (
        clean["order_value_inr"]
        .astype("string")
        .str.replace(r"(?i)INR|₹|,", "", regex=True)
        .str.strip()
    )

    clean["order_value_inr"] = pd.to_numeric(
        clean["order_value_inr"],
        errors="coerce"
    )

    audit("STEP 3: DATE AND CURRENCY CONVERSION")

    # STEP 4: Invalid item and negative/non-positive distance removal
    clean["items"] = pd.to_numeric(
        clean["items"], errors="coerce"
    )

    clean["distance_km"] = pd.to_numeric(
        clean["distance_km"], errors="coerce"
    )

    valid_rows = (
        clean["items"].gt(0)
        & (
            clean["distance_km"].isna()
            | clean["distance_km"].gt(0)
        )
    )

    clean = clean.loc[valid_rows].copy()
    audit("STEP 4: INVALID RECORD REMOVAL")

    # FINAL VALIDATION
    expected_cities = {
        "Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"
    }

    assert clean["order_id"].is_unique
    assert clean["items"].ge(1).all()
    assert clean["distance_km"].dropna().gt(0).all()
    assert pd.api.types.is_numeric_dtype(clean["order_value_inr"])
    assert clean["order_ts"].notna().all()
    assert set(clean["city"].dropna().unique()) == expected_cities
    assert clean["order_ts"].between(
        pd.Timestamp("2026-01-01"),
        pd.Timestamp("2026-04-30 23:59:59")
    ).all()

    print("\nCleaning validation passed.")
    print("Final shape:", clean.shape)

    return clean
