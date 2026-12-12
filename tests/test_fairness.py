
import numpy as np
import pandas as pd
import pytest

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)


def calculate_city_metrics(actual, predicted):
    actual = np.asarray(actual)
    predicted = np.asarray(predicted)

    true_negative = (
        ((actual == 0) & (predicted == 0)).sum()
    )

    false_positive = (
        ((actual == 0) & (predicted == 1)).sum()
    )

    false_negative = (
        ((actual == 1) & (predicted == 0)).sum()
    )

    true_positive = (
        ((actual == 1) & (predicted == 1)).sum()
    )

    false_positive_rate = (
        false_positive / (false_positive + true_negative)
        if (false_positive + true_negative) > 0
        else 0
    )

    false_negative_rate = (
        false_negative / (false_negative + true_positive)
        if (false_negative + true_positive) > 0
        else 0
    )

    return {
        "sample_count": len(actual),
        "actual_cancelled": int(actual.sum()),
        "predicted_cancelled": int(predicted.sum()),
        "accuracy": round(accuracy_score(actual, predicted), 4),
        "precision": round(
            precision_score(actual, predicted, zero_division=0), 4
        ),
        "recall": round(
            recall_score(actual, predicted, zero_division=0), 4
        ),
        "f1_score": round(
            f1_score(actual, predicted, zero_division=0), 4
        ),
        "false_positive_rate": round(false_positive_rate, 4),
        "false_negative_rate": round(false_negative_rate, 4),
    }


def test_city_metrics_return_expected_fields():
    result = calculate_city_metrics(
        [0, 0, 1, 1],
        [0, 1, 1, 0]
    )

    expected_fields = {
        "sample_count",
        "actual_cancelled",
        "predicted_cancelled",
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "false_positive_rate",
        "false_negative_rate",
    }

    assert set(result.keys()) == expected_fields


def test_city_metrics_calculate_accuracy():
    result = calculate_city_metrics(
        [0, 0, 1, 1],
        [0, 1, 1, 0]
    )

    assert result["accuracy"] == 0.5


def test_city_metrics_calculate_false_positive_rate():
    result = calculate_city_metrics(
        [0, 0, 1, 1],
        [0, 1, 1, 0]
    )

    assert result["false_positive_rate"] == 0.5


def test_city_metrics_calculate_false_negative_rate():
    result = calculate_city_metrics(
        [0, 0, 1, 1],
        [0, 1, 1, 0]
    )

    assert result["false_negative_rate"] == 0.5


def test_city_metrics_perfect_predictions():
    result = calculate_city_metrics(
        [0, 0, 1, 1],
        [0, 0, 1, 1]
    )

    assert result["accuracy"] == 1.0
    assert result["precision"] == 1.0
    assert result["recall"] == 1.0
    assert result["f1_score"] == 1.0
    assert result["false_positive_rate"] == 0.0
    assert result["false_negative_rate"] == 0.0


def test_city_metrics_handle_no_positive_predictions():
    result = calculate_city_metrics(
        [0, 0, 1, 1],
        [0, 0, 0, 0]
    )

    assert result["precision"] == 0.0
    assert result["recall"] == 0.0
    assert result["f1_score"] == 0.0


def test_city_metrics_handle_no_negative_actuals():
    result = calculate_city_metrics(
        [1, 1, 1],
        [1, 0, 1]
    )

    assert result["false_positive_rate"] == 0.0


def test_city_groups_are_identified():
    data = pd.DataFrame({
        "city": ["Delhi", "Mumbai", "Delhi", "Pune"]
    })

    assert sorted(data["city"].unique().tolist()) == [
        "Delhi", "Mumbai", "Pune"
    ]
