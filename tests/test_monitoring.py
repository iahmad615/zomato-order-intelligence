
import json

import pytest

from src import monitoring


@pytest.fixture
def temporary_logs(tmp_path, monkeypatch):
    log_file = tmp_path / "prediction_logs.jsonl"

    monkeypatch.setattr(monitoring, "LOG_DIR", tmp_path)
    monkeypatch.setattr(monitoring, "LOG_FILE", log_file)

    return log_file


def test_make_json_safe_handles_non_finite_values():
    result = monitoring.make_json_safe({
        "value": float("nan"),
        "scores": [1.0, float("inf"), 2.0]
    })

    assert result == {
        "value": None,
        "scores": [1.0, None, 2.0]
    }


def test_valid_eta_prediction():
    errors = monitoring.validate_prediction("eta", 35.5)

    assert errors == []


def test_invalid_eta_prediction():
    errors = monitoring.validate_prediction("eta", 0)

    assert "ETA prediction must be positive" in errors


def test_valid_cancellation_prediction():
    errors = monitoring.validate_prediction("cancellation", 1)

    assert errors == []


def test_invalid_cancellation_prediction():
    errors = monitoring.validate_prediction("cancellation", 2)

    assert "Cancellation prediction must be 0 or 1" in errors


def test_none_prediction_is_invalid():
    errors = monitoring.validate_prediction("eta", None)

    assert "Prediction cannot be None" in errors


def test_log_prediction_creates_jsonl_record(temporary_logs):
    record = monitoring.log_prediction(
        "eta",
        {"distance_km": 5},
        35.5
    )

    assert record["is_valid"] is True
    assert record["prediction"] == 35.5
    assert temporary_logs.exists()

    saved_record = json.loads(
        temporary_logs.read_text(encoding="utf-8").strip()
    )

    assert saved_record["model_name"] == "eta"
    assert saved_record["is_valid"] is True


def test_invalid_prediction_is_logged(temporary_logs):
    record = monitoring.log_prediction(
        "eta",
        {"distance_km": 5},
        -10
    )

    assert record["is_valid"] is False
    assert len(record["validation_errors"]) > 0


def test_monitoring_summary(temporary_logs):
    monitoring.log_prediction("eta", {"distance_km": 5}, 35.5)
    monitoring.log_prediction("cancellation", {"items": 2}, 1)
    monitoring.log_prediction("eta", {"distance_km": 3}, -5)

    summary = monitoring.get_monitoring_summary()

    assert summary["total_predictions"] == 3
    assert summary["valid_predictions"] == 2
    assert summary["invalid_predictions"] == 1
    assert summary["model_counts"] == {
        "eta": 2,
        "cancellation": 1
    }


def test_empty_monitoring_summary(temporary_logs):
    summary = monitoring.get_monitoring_summary()

    assert summary["total_predictions"] == 0
    assert summary["valid_predictions"] == 0
    assert summary["invalid_predictions"] == 0
    assert summary["model_counts"] == {}
