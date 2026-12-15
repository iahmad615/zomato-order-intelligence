
import json
import math
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOG_DIR = PROJECT_ROOT / "logs"
LOG_FILE = LOG_DIR / "prediction_logs.jsonl"


def make_json_safe(value):
    """Convert non-finite numbers into JSON-safe values."""

    if hasattr(value, "tolist"):
        return make_json_safe(value.tolist())

    if isinstance(value, float) and not math.isfinite(value):
        return None

    if isinstance(value, dict):
        return {
            key: make_json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [
            make_json_safe(item)
            for item in value
        ]

    return value


def validate_prediction(model_name, prediction):
    """Validate a prediction record before logging."""

    errors = []

    if not isinstance(model_name, str) or model_name not in (
        "eta",
        "cancellation"
    ):
        errors.append("Invalid model name")

    if prediction is None:
        errors.append("Prediction cannot be None")

    elif isinstance(prediction, bool):
        errors.append("Prediction must be numeric")

    elif isinstance(prediction, (int, float)):
        if not math.isfinite(prediction):
            errors.append("Prediction must be finite")

        if model_name == "eta" and prediction <= 0:
            errors.append("ETA prediction must be positive")

        if model_name == "cancellation" and prediction not in (0, 1):
            errors.append("Cancellation prediction must be 0 or 1")

    else:
        errors.append("Prediction must be numeric")

    return errors


def log_prediction(model_name, input_data, prediction):
    """Validate and save one prediction as a JSONL record."""

    input_data = make_json_safe(input_data)
    prediction = make_json_safe(prediction)

    errors = validate_prediction(model_name, prediction)

    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model_name": model_name,
        "input": input_data,
        "prediction": prediction,
        "is_valid": len(errors) == 0,
        "validation_errors": errors
    }

    LOG_DIR.mkdir(parents=True, exist_ok=True)

    with LOG_FILE.open("a", encoding="utf-8") as file:
        file.write(
            json.dumps(record, allow_nan=False) + "\n"
        )

    return record


def get_monitoring_summary():
    """Return basic statistics from saved prediction logs."""

    if not LOG_FILE.exists():
        return {
            "total_predictions": 0,
            "valid_predictions": 0,
            "invalid_predictions": 0,
            "model_counts": {}
        }

    total = 0
    valid = 0
    invalid = 0
    model_counts = {}

    with LOG_FILE.open("r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue

            record = json.loads(line)
            total += 1

            if record["is_valid"]:
                valid += 1
            else:
                invalid += 1

            model_name = record["model_name"]
            model_counts[model_name] = (
                model_counts.get(model_name, 0) + 1
            )

    return {
        "total_predictions": total,
        "valid_predictions": valid,
        "invalid_predictions": invalid,
        "model_counts": model_counts
    }


if __name__ == "__main__":
    print("Monitoring module loaded successfully.")
    print(get_monitoring_summary())
