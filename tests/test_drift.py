
import numpy as np
import pandas as pd
import pytest

from src import drift


def test_benjamini_hochberg_empty_input():
    assert drift.benjamini_hochberg([]) == []


def test_benjamini_hochberg_adjusts_p_values():
    result = drift.benjamini_hochberg(
        [0.01, 0.04, 0.03]
    )

    assert result == pytest.approx(
        [0.03, 0.04, 0.04]
    )


def test_benjamini_hochberg_limits_values_to_one():
    result = drift.benjamini_hochberg(
        [0.5, 0.8, 0.9]
    )

    assert all(0 <= value <= 1 for value in result)


def test_numeric_drift_returns_expected_fields():
    reference = pd.DataFrame({
        "distance_km": [1, 2, 3, 4, 5]
    })

    current = pd.DataFrame({
        "distance_km": [10, 11, 12, 13, 14]
    })

    result = drift.detect_numeric_drift(
        reference, current, "distance_km"
    )

    assert result["feature"] == "distance_km"
    assert result["feature_type"] == "numerical"
    assert result["test"] == "KS"
    assert 0 <= result["p_value"] <= 1
    assert result["current_mean"] > result["reference_mean"]


def test_numeric_drift_handles_missing_values():
    reference = pd.DataFrame({
        "distance_km": [1.0, 2.0, np.nan, 4.0]
    })

    current = pd.DataFrame({
        "distance_km": [2.0, 3.0, 4.0, np.nan]
    })

    result = drift.detect_numeric_drift(
        reference, current, "distance_km"
    )

    assert result["reference_mean"] == pytest.approx(7 / 3)
    assert result["current_mean"] == pytest.approx(3.0)


def test_categorical_drift_returns_expected_fields():
    reference = pd.DataFrame({
        "city": ["Delhi", "Delhi", "Mumbai", "Mumbai"]
    })

    current = pd.DataFrame({
        "city": ["Delhi", "Mumbai", "Delhi", "Mumbai"]
    })

    result = drift.detect_categorical_drift(
        reference, current, "city"
    )

    assert result["feature"] == "city"
    assert result["feature_type"] == "categorical"
    assert result["test"] == "Chi-Square"
    assert 0 <= result["p_value"] <= 1


def test_categorical_drift_handles_missing_values():
    reference = pd.DataFrame({
        "weather": ["Clear", "Rain", None, "Clear"]
    })

    current = pd.DataFrame({
        "weather": ["Rain", "Clear", None, "Rain"]
    })

    result = drift.detect_categorical_drift(
        reference, current, "weather"
    )

    assert result["feature"] == "weather"
    assert 0 <= result["p_value"] <= 1


def test_categorical_drift_single_category():
    reference = pd.DataFrame({
        "city": ["Delhi", "Delhi", "Delhi"]
    })

    current = pd.DataFrame({
        "city": ["Delhi", "Delhi", "Delhi"]
    })

    result = drift.detect_categorical_drift(
        reference, current, "city"
    )

    assert result["statistic"] == 0.0
    assert result["p_value"] == 1.0
