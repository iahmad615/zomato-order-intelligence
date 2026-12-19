
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.cleaning import clean_orders
from src.features import (
    add_time_features,
    fit_imputation_values,
    apply_imputation,
)


def create_data_split(df: pd.DataFrame):
    """Create reproducible stratified 80/20 train-test split."""

    if "cancelled" not in df.columns:
        raise ValueError("Target column 'cancelled' is missing.")

    featured = add_time_features(clean_orders(df))

    train_df, test_df = train_test_split(
        featured,
        test_size=0.20,
        random_state=42,
        stratify=featured["cancelled"],
    )

    return train_df.copy(), test_df.copy()


if __name__ == "__main__":
    raw = pd.read_csv("data/orders.csv")

    train_df, test_df = create_data_split(raw)

    # Learn imputation values from training data only
    imputation_values = fit_imputation_values(train_df)

    # Apply the same values to both datasets
    train_imputed = apply_imputation(
        train_df, imputation_values
    )
    test_imputed = apply_imputation(
        test_df, imputation_values
    )

    output_dir = Path("data/processed")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save original split datasets
    train_df.to_csv(
        output_dir / "train_orders.csv", index=False
    )
    test_df.to_csv(
        output_dir / "test_orders.csv", index=False
    )

    # Save imputed datasets separately
    train_imputed.to_csv(
        output_dir / "train_orders_imputed.csv", index=False
    )
    test_imputed.to_csv(
        output_dir / "test_orders_imputed.csv", index=False
    )

    print("\nTRAIN/TEST IMPUTATION SUMMARY")
    print("Training rows:", len(train_imputed))
    print("Testing rows:", len(test_imputed))
    print("\nImputation values:", imputation_values)

    columns = [
        "distance_km",
        "prep_time_min",
        "rider_load",
        "weather",
    ]

    print("\nTraining missing values:")
    print(train_imputed[columns].isna().sum())

    print("\nTesting missing values:")
    print(test_imputed[columns].isna().sum())

    print("\nSaved files:")
    print(output_dir / "train_orders_imputed.csv")
    print(output_dir / "test_orders_imputed.csv")
