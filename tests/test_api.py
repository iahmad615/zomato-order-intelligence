
from fastapi.testclient import TestClient

from src.api import app


client = TestClient(app)


def test_home_endpoint():
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["status"] == "success"


def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_eta_prediction():
    payload = {
        "distance_km": 4.5,
        "avg_prep_min": 18.2,
        "weather": "clear",
        "city": "Bengaluru",
        "order_hour": 19,
        "is_peak_hour": 1,
        "items": 2,
        "order_day": 4,
        "is_weekend": 0,
        "order_month": 12,
        "time_of_day": "Evening"
    }

    response = client.post("/predict/eta", json=payload)

    assert response.status_code == 200

    result = response.json()

    assert result["status"] == "success"
    assert result["model"] == "eta_order_placement"
    assert result["predicted_delivery_time_min"] > 0


def test_cancellation_prediction():
    payload = {
        "city": "Bengaluru",
        "items": 2,
        "order_value_inr": 450.0,
        "distance_km": 4.5,
        "weather": "clear",
        "payment_mode": "upi",
        "promo_used": 0,
        "order_hour": 19,
        "order_day": 4,
        "is_weekend": 0,
        "order_month": 12,
        "time_of_day": "Evening"
    }

    response = client.post(
        "/predict/cancellation",
        json=payload
    )

    assert response.status_code == 200

    result = response.json()

    assert result["status"] == "success"
    assert result["model"] == "cancellation_logistic_regression"
    assert 0 <= result["cancellation_probability"] <= 1
    assert result["predicted_label"] in [0, 1]
    assert result["prediction"] in ["cancelled", "not_cancelled"]


def test_eta_invalid_order_hour():
    payload = {
        "distance_km": 4.5,
        "avg_prep_min": 18.2,
        "weather": "clear",
        "city": "Bengaluru",
        "order_hour": 25,
        "is_peak_hour": 1,
        "items": 2,
        "order_day": 4,
        "is_weekend": 0,
        "order_month": 12,
        "time_of_day": "Evening"
    }

    response = client.post("/predict/eta", json=payload)

    assert response.status_code == 422


def test_eta_rejects_extra_fields():
    payload = {
        "distance_km": 4.5,
        "avg_prep_min": 18.2,
        "weather": "clear",
        "city": "Bengaluru",
        "order_hour": 19,
        "is_peak_hour": 1,
        "items": 2,
        "order_day": 4,
        "is_weekend": 0,
        "order_month": 12,
        "time_of_day": "Evening",
        "unexpected_field": "invalid"
    }

    response = client.post("/predict/eta", json=payload)

    assert response.status_code == 422
