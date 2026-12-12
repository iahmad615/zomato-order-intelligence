
import numpy as np
import pandas as pd

from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "delivery_time_min",
    "order_hour",
    "order_day",
    "is_weekend",
    "order_month",
]


def sample_data(rows=100):
    rng = np.random.default_rng(42)

    return pd.DataFrame({
        "items": rng.integers(1, 6, rows),
        "order_value_inr": rng.uniform(100, 1000, rows),
        "distance_km": rng.uniform(1, 15, rows),
        "prep_time_min": rng.uniform(5, 40, rows),
        "rider_load": rng.integers(1, 5, rows),
        "delivery_time_min": rng.uniform(15, 100, rows),
        "order_hour": rng.integers(0, 24, rows),
        "order_day": rng.integers(0, 7, rows),
        "is_weekend": rng.integers(0, 2, rows),
        "order_month": rng.integers(1, 13, rows),
    })


def create_pipeline():
    return Pipeline([
        ("scaler", StandardScaler()),
        (
            "isolation_forest",
            IsolationForest(
                n_estimators=200,
                contamination=0.01,
                random_state=42,
                n_jobs=-1,
            ),
        ),
    ])


def test_feature_list_contains_expected_features():
    assert len(FEATURES) == 10
    assert "delivery_time_min" in FEATURES


def test_sample_data_has_no_missing_values():
    data = sample_data()

    assert data[FEATURES].isnull().sum().sum() == 0


def test_pipeline_fits_successfully():
    data = sample_data()
    pipeline = create_pipeline()

    pipeline.fit(data[FEATURES])

    assert isinstance(pipeline, Pipeline)
    assert isinstance(
        pipeline.named_steps["isolation_forest"],
        IsolationForest
    )


def test_predictions_use_valid_labels():
    data = sample_data()
    pipeline = create_pipeline()

    pipeline.fit(data[FEATURES])
    predictions = pipeline.predict(data[FEATURES])

    assert set(np.unique(predictions)).issubset({-1, 1})


def test_anomaly_scores_are_finite():
    data = sample_data()
    pipeline = create_pipeline()

    pipeline.fit(data[FEATURES])
    scores = -pipeline.decision_function(data[FEATURES])

    assert np.isfinite(scores).all()


def test_anomaly_flag_matches_prediction():
    predictions = np.array([1, -1, 1, -1])

    anomaly_flags = (predictions == -1).astype(int)

    assert anomaly_flags.tolist() == [0, 1, 0, 1]


def test_missing_feature_is_detected():
    data = sample_data()
    data = data.drop(columns=["distance_km"])

    missing_columns = [
        column for column in FEATURES
        if column not in data.columns
    ]

    assert missing_columns == ["distance_km"]


def test_missing_values_are_detected():
    data = sample_data()
    data.loc[0, "distance_km"] = np.nan

    assert data[FEATURES].isnull().any().any()
