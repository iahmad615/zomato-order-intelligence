
import pytest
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
        "distance_km": 5.0,
        "avg_prep_min": 20.0,
        "weather": "Clear",
        "city": "Mumbai",
        "order_hour": 14,
        "is_peak_hour": 0,
        "items": 2,
        "order_day": 2,
        "is_weekend": 0,
        "order_month": 4,
        "time_of_day": "Afternoon",
    }

    response = client.post("/predict/eta", json=payload)

    assert response.json()["model"] == "eta_order_placement"
    assert response.status_code == 200
    assert response.json()["status"] == "success"
    assert response.json()["predicted_delivery_time_min"] > 0


def test_eta_invalid_order_hour():
    payload = {
        "distance_km": 5.0,
        "avg_prep_min": 20.0,
        "weather": "Clear",
        "city": "Mumbai",
        "order_hour": 25,
        "is_peak_hour": 0,
        "items": 2,
        "order_day": 2,
        "is_weekend": 0,
        "order_month": 4,
        "time_of_day": "Afternoon",
    }

    response = client.post("/predict/eta", json=payload)

    assert response.status_code == 422


def test_eta_rejects_extra_fields():
    payload = {
        "distance_km": 5.0,
        "avg_prep_min": 20.0,
        "weather": "Clear",
        "city": "Mumbai",
        "order_hour": 14,
        "is_peak_hour": 0,
        "items": 2,
        "order_day": 2,
        "is_weekend": 0,
        "order_month": 4,
        "time_of_day": "Afternoon",
        "unexpected_field": 123,
    }

    response = client.post("/predict/eta", json=payload)

    assert response.status_code == 422


def test_cancellation_prediction():
    payload = {
        "city": "Mumbai",
        "items": 2,
        "order_value_inr": 500.0,
        "distance_km": 5.0,
        "weather": "Clear",
        "payment_mode": "UPI",
        "promo_used": 1,
        "order_hour": 14,
        "order_day": 2,
        "is_weekend": 0,
        "order_month": 4,
        "time_of_day": "Afternoon",
    }

    response = client.post(
        "/predict/cancellation",
        json=payload,
    )
    assert response.json()["model"] == "cancellation_logistic_regression"
    assert response.json()["predicted_label"] in [0, 1]
    assert response.json()["prediction"] in ["cancelled", "not_cancelled"]
    assert response.status_code == 200
    assert response.json()["status"] == "success"
    assert 0 <= response.json()["cancellation_probability"] <= 1


def test_eta_rejects_infinity():
    payload = """
    {
        "distance_km": Infinity,
        "avg_prep_min": 20.0,
        "weather": "Clear",
        "city": "Mumbai",
        "order_hour": 14,
        "is_peak_hour": 0,
        "items": 2,
        "order_day": 2,
        "is_weekend": 0,
        "order_month": 4,
        "time_of_day": "Afternoon"
    }
    """

    response = client.post(
        "/predict/eta",
        content=payload,
        headers={"Content-Type": "application/json"},
    )

    assert response.status_code == 422


def test_eta_rejects_whitespace_city():
    payload = {
        "distance_km": 5.0,
        "avg_prep_min": 20.0,
        "weather": "Clear",
        "city": "   ",
        "order_hour": 14,
        "is_peak_hour": 0,
        "items": 2,
        "order_day": 2,
        "is_weekend": 0,
        "order_month": 4,
        "time_of_day": "Afternoon",
    }

    response = client.post("/predict/eta", json=payload)

    assert response.status_code == 422


def test_eta_rejects_inconsistent_peak_hour():
    payload = {
        "distance_km": 5.0,
        "avg_prep_min": 20.0,
        "weather": "Clear",
        "city": "Mumbai",
        "order_hour": 20,
        "is_peak_hour": 0,
        "items": 2,
        "order_day": 2,
        "is_weekend": 0,
        "order_month": 4,
        "time_of_day": "Evening",
    }

    response = client.post("/predict/eta", json=payload)

    assert response.status_code == 422


def test_eta_rejects_inconsistent_weekend():
    payload = {
        "distance_km": 5.0,
        "avg_prep_min": 20.0,
        "weather": "Clear",
        "city": "Mumbai",
        "order_hour": 14,
        "is_peak_hour": 0,
        "items": 2,
        "order_day": 6,
        "is_weekend": 0,
        "order_month": 4,
        "time_of_day": "Afternoon",
    }

    response = client.post("/predict/eta", json=payload)

    assert response.status_code == 422


def test_cancellation_rejects_infinity():
    payload = """
    {
        "city": "Mumbai",
        "items": 2,
        "order_value_inr": Infinity,
        "distance_km": 5.0,
        "weather": "Clear",
        "payment_mode": "UPI",
        "promo_used": 1,
        "order_hour": 14,
        "order_day": 2,
        "is_weekend": 0,
        "order_month": 4,
        "time_of_day": "Afternoon"
    }
    """

    response = client.post(
        "/predict/cancellation",
        content=payload,
        headers={"Content-Type": "application/json"},
    )

    assert response.status_code == 422


def test_cancellation_rejects_inconsistent_weekend():
    payload = {
        "city": "Mumbai",
        "items": 2,
        "order_value_inr": 500.0,
        "distance_km": 5.0,
        "weather": "Clear",
        "payment_mode": "UPI",
        "promo_used": 1,
        "order_hour": 14,
        "order_day": 6,
        "is_weekend": 0,
        "order_month": 4,
        "time_of_day": "Afternoon",
    }

    response = client.post(
        "/predict/cancellation",
        json=payload,
    )

    assert response.status_code == 422
