
import numpy as np
import pandas as pd

from pathlib import Path
from scipy.stats import chi2_contingency, ks_2samp


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "clean_orders.csv"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "drift_report.csv"

SIGNIFICANCE_LEVEL = 0.05
REFERENCE_RATIO = 0.80


NUMERIC_FEATURES = [
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load"
]

CATEGORICAL_FEATURES = [
    "items",
    "city",
    "weather",
    "payment_mode",
    "promo_used",
    "order_hour",
    "order_day",
    "is_weekend",
    "order_month",
    "time_of_day"
]


def benjamini_hochberg(p_values):
    """Adjust p-values to control the false discovery rate."""

    p_values = np.asarray(p_values, dtype=float)

    total = len(p_values)

    if total == 0:
        return []

    sorted_indices = np.argsort(p_values)
    sorted_p_values = p_values[sorted_indices]

    adjusted = np.empty(total, dtype=float)

    adjusted_sorted = (
        sorted_p_values * total /
        np.arange(1, total + 1)
    )

    adjusted_sorted = np.minimum.accumulate(
        adjusted_sorted[::-1]
    )[::-1]

    adjusted[sorted_indices] = np.minimum(
        adjusted_sorted, 1.0
    )

    return adjusted.tolist()


def detect_numeric_drift(reference, current, feature):
    """Detect numerical feature drift using the KS test."""

    reference_values = reference[feature].dropna()
    current_values = current[feature].dropna()

    statistic, p_value = ks_2samp(
        reference_values,
        current_values
    )

    return {
        "feature": feature,
        "feature_type": "numerical",
        "test": "KS",
        "statistic": statistic,
        "p_value": p_value,
        "reference_mean": reference_values.mean(),
        "current_mean": current_values.mean()
    }


def detect_categorical_drift(reference, current, feature):
    """Detect categorical feature drift using Chi-Square."""

    reference_values = (
        reference[feature].fillna("__MISSING__").astype(str)
    )

    current_values = (
        current[feature].fillna("__MISSING__").astype(str)
    )

    categories = sorted(
        set(reference_values.unique()) |
        set(current_values.unique())
    )

    reference_counts = (
        reference_values.value_counts()
        .reindex(categories, fill_value=0)
    )

    current_counts = (
        current_values.value_counts()
        .reindex(categories, fill_value=0)
    )

    contingency_table = np.array([
        reference_counts.values,
        current_counts.values
    ])

    # Remove categories absent from both distributions.
    contingency_table = contingency_table[
        :, contingency_table.sum(axis=0) > 0
    ]

    if contingency_table.shape[1] < 2:
        statistic = 0.0
        p_value = 1.0
    else:
        statistic, p_value, _, _ = chi2_contingency(
            contingency_table
        )

    return {
        "feature": feature,
        "feature_type": "categorical",
        "test": "Chi-Square",
        "statistic": statistic,
        "p_value": p_value,
        "reference_mean": np.nan,
        "current_mean": np.nan
    }


def main():
    """Run chronological feature drift analysis."""

    print("Loading processed order data...")

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    required_features = (
        NUMERIC_FEATURES + CATEGORICAL_FEATURES
    )

    missing_columns = [
        column for column in required_features
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if "order_ts" not in df.columns:
        raise ValueError("order_ts column is missing.")

    df["order_ts"] = pd.to_datetime(
        df["order_ts"],
        errors="coerce"
    )

    df = df.dropna(subset=["order_ts"])
    df = df.sort_values("order_ts").reset_index(drop=True)

    split_index = int(len(df) * REFERENCE_RATIO)

    reference = df.iloc[:split_index].copy()
    current = df.iloc[split_index:].copy()

    if reference.empty or current.empty:
        raise ValueError(
            "Reference or current dataset is empty."
        )

    print(f"Total records: {len(df)}")
    print(f"Reference records: {len(reference)}")
    print(f"Current records: {len(current)}")

    print(
        "\nReference period:",
        reference["order_ts"].min(),
        "to",
        reference["order_ts"].max()
    )

    print(
        "Current period:",
        current["order_ts"].min(),
        "to",
        current["order_ts"].max()
    )

    results = []

    print("\nChecking numerical features...")

    for feature in NUMERIC_FEATURES:
        results.append(
            detect_numeric_drift(
                reference, current, feature
            )
        )

    print("Checking categorical features...")

    for feature in CATEGORICAL_FEATURES:
        results.append(
            detect_categorical_drift(
                reference, current, feature
            )
        )

    report = pd.DataFrame(results)

    report["adjusted_p_value"] = (
        benjamini_hochberg(report["p_value"])
    )

    report["drift_detected"] = (
        report["adjusted_p_value"] < SIGNIFICANCE_LEVEL
    )

    report = report.sort_values(
        "adjusted_p_value"
    ).reset_index(drop=True)

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    report.to_csv(OUTPUT_PATH, index=False)

    drifted_features = int(
        report["drift_detected"].sum()
    )

    total_features = len(report)

    print("\n========== DRIFT SUMMARY ==========")

    print(f"Features checked: {total_features}")
    print(f"Drifted features: {drifted_features}")
    print(
        f"Stable features: {total_features - drifted_features}"
    )

    print(
        "\nOverall status:",
        "DRIFT DETECTED"
        if drifted_features > 0
        else "NO SIGNIFICANT DRIFT"
    )

    print("\n========== FEATURE RESULTS ==========")

    print(
        report[
            [
                "feature",
                "test",
                "p_value",
                "adjusted_p_value",
                "drift_detected"
            ]
        ].to_string(index=False)
    )

    print(f"\nReport saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
