
import pandas as pd


def build_features(df: pd.DataFrame, freq_counts: dict) -> pd.DataFrame:
    """Add training-derived restaurant frequency safely for training and API."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")

    if freq_counts is None:
        raise ValueError("freq_counts cannot be None.")

    result = df.copy()

    if "restaurant_id" in result.columns:
        result["restaurant_frequency"] = (
            result["restaurant_id"].map(freq_counts).fillna(0).astype(float)
        )
    else:
        # API requests do not contain restaurant_id.
        # Use the training-derived mean frequency as a neutral fallback.
        fallback_frequency = (
            float(sum(freq_counts.values()) / len(freq_counts))
            if freq_counts
            else 0.0
        )
        result["restaurant_frequency"] = fallback_frequency

    return result


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create time-based features without modifying the original DataFrame."""
    if "order_ts" not in df.columns:
        raise ValueError("Required column 'order_ts' is missing.")

    result = df.copy()
    result["order_ts"] = pd.to_datetime(result["order_ts"], errors="coerce")

    if result["order_ts"].isna().any():
        raise ValueError("Invalid or missing order timestamps found.")

    result["order_hour"] = result["order_ts"].dt.hour
    result["order_day"] = result["order_ts"].dt.dayofweek
    result["is_weekend"] = result["order_day"].isin([5, 6]).astype(int)
    result["order_month"] = result["order_ts"].dt.month

    result["time_of_day"] = pd.cut(
        result["order_hour"],
        bins=[-1, 5, 11, 16, 20, 23],
        labels=["Night", "Morning", "Afternoon", "Evening", "Night"],
        ordered=False
    ).astype("string")

    return result


def calculate_iqr_outliers(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    columns=None
):
    """Calculate IQR fences on training data and apply them to both datasets."""
    if columns is None:
        columns = [
            "items",
            "order_value_inr",
            "distance_km",
            "prep_time_min",
            "rider_load",
            "delivery_time_min",
        ]

    missing_train = set(columns) - set(train_df.columns)
    missing_test = set(columns) - set(test_df.columns)

    if missing_train or missing_test:
        raise ValueError(
            f"Missing columns. Train: {missing_train}, Test: {missing_test}"
        )

    bounds = {}
    results = []

    for column in columns:
        train_values = pd.to_numeric(train_df[column], errors="coerce")
        test_values = pd.to_numeric(test_df[column], errors="coerce")

        q1 = train_values.quantile(0.25)
        q3 = train_values.quantile(0.75)
        iqr = q3 - q1

        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        train_outliers = (
            (train_values < lower) | (train_values > upper)
        ).sum()

        test_outliers = (
            (test_values < lower) | (test_values > upper)
        ).sum()

        bounds[column] = {
            "q1": q1,
            "q3": q3,
            "iqr": iqr,
            "lower": lower,
            "upper": upper,
        }

        results.append({
            "feature": column,
            "Q1": q1,
            "Q3": q3,
            "IQR": iqr,
            "lower_fence": lower,
            "upper_fence": upper,
            "train_outliers": int(train_outliers),
            "test_outliers": int(test_outliers),
        })

    return bounds, pd.DataFrame(results)


def fit_imputation_values(train_df: pd.DataFrame):
    """Learn imputation values from training data only."""
    numeric_columns = [
        "distance_km",
        "prep_time_min",
        "rider_load",
    ]

    medians = {}

    for column in numeric_columns:
        medians[column] = pd.to_numeric(
            train_df[column], errors="coerce"
        ).median()

        if pd.isna(medians[column]):
            raise ValueError(f"Cannot calculate median for {column}")

    if train_df["weather"].dropna().empty:
        raise ValueError("Cannot calculate weather mode.")

    return {
        "medians": medians,
        "weather_mode": train_df["weather"].mode().iloc[0],
    }


def apply_imputation(df: pd.DataFrame, imputation_values: dict):
    """Apply training-derived imputation values to a dataset."""
    result = df.copy()

    for column, value in imputation_values["medians"].items():
        result[column] = result[column].fillna(value)

    result["weather"] = result["weather"].fillna(
        imputation_values["weather_mode"]
    )

    return result
