
from pathlib import Path

import pandas as pd
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "clean_orders.csv"


@pytest.fixture(scope="module")
def clean_orders():
    """Load the cleaned order dataset once for all tests."""
    return pd.read_csv(DATA_PATH)


def test_clean_orders_file_exists():
    assert DATA_PATH.exists()


def test_clean_orders_dataset_is_not_empty(clean_orders):
    assert not clean_orders.empty
    assert len(clean_orders.columns) > 0


def test_required_columns_exist(clean_orders):
    required_columns = {
        "order_id",
        "customer_id",
        "restaurant_id",
        "city",
        "items",
        "order_value_inr",
        "distance_km",
        "weather",
        "payment_mode",
        "cancelled",
        "order_hour",
        "order_day",
        "order_month",
    }

    assert required_columns.issubset(set(clean_orders.columns))


def test_missing_values_are_preserved_only_in_expected_columns(clean_orders):
    expected_missing_columns = {
        "distance_km",
        "prep_time_min",
        "rider_load",
        "weather",
    }

    missing_counts = clean_orders.isnull().sum()

    actual_missing_columns = set(
        missing_counts[missing_counts > 0].index
    )

    assert actual_missing_columns.issubset(expected_missing_columns)

    assert missing_counts.drop(
        labels=list(expected_missing_columns),
        errors="ignore"
    ).sum() == 0


def test_expected_missing_values_exist(clean_orders):
    expected_missing_columns = {
        "distance_km",
        "prep_time_min",
        "rider_load",
        "weather",
    }

    missing_counts = clean_orders.isnull().sum()

    assert all(
        missing_counts[column] > 0
        for column in expected_missing_columns
    )

def test_order_ids_are_unique(clean_orders):
    assert clean_orders["order_id"].is_unique


def test_cancellation_target_is_binary(clean_orders):
    assert set(clean_orders["cancelled"].unique()).issubset({0, 1})


def test_order_items_are_positive(clean_orders):
    assert (clean_orders["items"] > 0).all()


def test_binary_features_have_valid_values(clean_orders):
    binary_columns = ["cancelled", "promo_used", "is_weekend"]

    for column in binary_columns:
        assert set(clean_orders[column].unique()).issubset({0, 1})


def test_order_time_features_are_in_valid_ranges(clean_orders):
    assert clean_orders["order_hour"].between(0, 23).all()
    assert clean_orders["order_day"].between(0, 6).all()
    assert clean_orders["order_month"].between(1, 12).all()
