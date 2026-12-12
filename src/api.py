
from pathlib import Path

import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field
from src.monitoring import log_prediction

# ==========================================
# 1. LOAD PROJECT MODELS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

ETA_MODEL_PATH = PROJECT_ROOT / "models" / "eta_order_placement.joblib"
CANCELLATION_MODEL_PATH = PROJECT_ROOT / "models" / "cancellation_model.joblib"

if not ETA_MODEL_PATH.exists():
    raise FileNotFoundError(f"ETA model not found: {ETA_MODEL_PATH}")

if not CANCELLATION_MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Cancellation model not found: {CANCELLATION_MODEL_PATH}"
    )

eta_model = joblib.load(ETA_MODEL_PATH)

cancellation_artifact = joblib.load(CANCELLATION_MODEL_PATH)

cancellation_model = cancellation_artifact["pipeline"]
cancellation_threshold = cancellation_artifact["threshold"]
cancellation_features = cancellation_artifact["feature_columns"]


# ==========================================
# 2. FASTAPI APPLICATION
# ==========================================

app = FastAPI(
    title="Zomato Order Intelligence API",
    description="API for order intelligence and machine learning predictions",
    version="1.0.0"
)


# ==========================================
# 3. ETA REQUEST SCHEMA
# ==========================================

class ETAPredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    distance_km: float = Field(gt=0)
    avg_prep_min: float = Field(gt=0)
    weather: str = Field(min_length=1)
    city: str = Field(min_length=1)
    order_hour: int = Field(ge=0, le=23)
    is_peak_hour: int = Field(ge=0, le=1)
    items: int = Field(ge=1)
    order_day: int = Field(ge=0, le=6)
    is_weekend: int = Field(ge=0, le=1)
    order_month: int = Field(ge=1, le=12)
    time_of_day: str = Field(min_length=1)


# ==========================================
# 4. CANCELLATION REQUEST SCHEMA
# ==========================================

class CancellationPredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    city: str = Field(min_length=1)
    items: int = Field(ge=1)
    order_value_inr: float = Field(ge=0)
    distance_km: float = Field(gt=0)
    weather: str = Field(min_length=1)
    payment_mode: str = Field(min_length=1)
    promo_used: int = Field(ge=0, le=1)
    order_hour: int = Field(ge=0, le=23)
    order_day: int = Field(ge=0, le=6)
    is_weekend: int = Field(ge=0, le=1)
    order_month: int = Field(ge=1, le=12)
    time_of_day: str = Field(min_length=1)


# ==========================================
# 5. BASIC ENDPOINTS
# ==========================================

@app.get("/")
def home():
    return {
        "message": "Zomato Order Intelligence API is running",
        "status": "success"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "Zomato Order Intelligence API"
    }


# ==========================================
# 6. ETA PREDICTION ENDPOINT
# ==========================================

@app.post("/predict/eta")
def predict_eta(request: ETAPredictionRequest):
    try:
        input_data = pd.DataFrame([request.model_dump()])

        prediction = float(eta_model.predict(input_data)[0])

        if not pd.notna(prediction) or prediction <= 0:
            raise HTTPException(
                status_code=500,
                detail="ETA model returned an invalid prediction"
            )

        log_prediction(
            model_name="eta",
            input_data=request.model_dump(),
            prediction=prediction
        )
        return {
            "status": "success",
            "model": "eta_order_placement",
            "predicted_delivery_time_min": round(prediction, 2)
        }

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail="ETA prediction failed"
        ) from error


# ==========================================
# 7. CANCELLATION PREDICTION ENDPOINT
# ==========================================

@app.post("/predict/cancellation")
def predict_cancellation(request: CancellationPredictionRequest):
    try:
        input_data = pd.DataFrame(
            [request.model_dump()]
        )

        input_data = input_data[cancellation_features]

        probabilities = cancellation_model.predict_proba(input_data)

        cancelled_probability = float(probabilities[0][1])

        predicted_label = int(
            cancelled_probability >= cancellation_threshold
        )

        prediction = (
            "cancelled" if predicted_label == 1
            else "not_cancelled"
        )
        log_prediction(
            model_name="cancellation",
            input_data=request.model_dump(),
            prediction=predicted_label
        )
        return {
            "status": "success",
            "model": "cancellation_logistic_regression",
            "cancellation_probability": round(
                cancelled_probability, 4
            ),
            "decision_threshold": cancellation_threshold,
            "predicted_label": predicted_label,
            "prediction": prediction
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail="Cancellation prediction failed"
        ) from error
