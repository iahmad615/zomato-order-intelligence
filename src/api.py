
from pathlib import Path
import math

import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, model_validator
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from src.monitoring import log_prediction


# ==========================================
# 1. LOAD PROJECT MODELS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

ETA_MODEL_PATH = PROJECT_ROOT / "models" / "eta_order_placement.joblib"
CANCELLATION_MODEL_PATH = (
    PROJECT_ROOT / "models" / "cancellation_model.joblib"
)

if not ETA_MODEL_PATH.exists():
    raise FileNotFoundError(f"ETA model not found: {ETA_MODEL_PATH}")

if not CANCELLATION_MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Cancellation model not found: {CANCELLATION_MODEL_PATH}"
    )

eta_model = joblib.load(ETA_MODEL_PATH)

cancellation_artifact = joblib.load(CANCELLATION_MODEL_PATH)

cancellation_model = cancellation_artifact["pipeline"]
cancellation_threshold = float(cancellation_artifact["threshold"])
cancellation_features = cancellation_artifact["feature_columns"]

if (
    not math.isfinite(cancellation_threshold)
    or not 0 <= cancellation_threshold <= 1
):
    raise ValueError("Invalid cancellation decision threshold")


# ==========================================
# 2. FASTAPI APPLICATION
# ==========================================

app = FastAPI(
    title="Zomato Order Intelligence API",
    description="API for order intelligence and machine learning predictions",
    version="1.0.0"
)
def sanitize_validation_errors(errors):
    sanitized = []

    for error in errors:
        clean_error = {}

        for key, value in error.items():
            if isinstance(value, float) and not math.isfinite(value):
                clean_error[key] = str(value)
            elif isinstance(value, dict):
                clean_error[key] = sanitize_validation_errors([value])[0]
            elif isinstance(value, (list, tuple)):
                clean_error[key] = [
                    str(item) if isinstance(item, float) and not math.isfinite(item)
                    else item
                    for item in value
                ]
            elif isinstance(value, Exception):
                clean_error[key] = str(value)
            else:
                clean_error[key] = value

        sanitized.append(clean_error)

    return sanitized


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request, exc):
    return JSONResponse(
        status_code=422,
        content={"detail": sanitize_validation_errors(exc.errors())}
    )

# ==========================================
# 3. SHARED REQUEST VALIDATION
# ==========================================

class BasePredictionRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False,
        str_strip_whitespace=True
    )


# ==========================================
# 4. ETA REQUEST SCHEMA
# ==========================================

class ETAPredictionRequest(BasePredictionRequest):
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

    @model_validator(mode="after")
    def validate_time_flags(self):
        expected_peak = int(19 <= self.order_hour <= 21)
        expected_weekend = int(self.order_day >= 5)

        if self.is_peak_hour != expected_peak:
            raise ValueError(
                "is_peak_hour must match order_hour (19 to 21)"
            )

        if self.is_weekend != expected_weekend:
            raise ValueError(
                "is_weekend must match order_day (5 or 6)"
            )

        return self


# ==========================================
# 5. CANCELLATION REQUEST SCHEMA
# ==========================================

class CancellationPredictionRequest(BasePredictionRequest):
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

    @model_validator(mode="after")
    def validate_weekend_flag(self):
        expected_weekend = int(self.order_day >= 5)

        if self.is_weekend != expected_weekend:
            raise ValueError(
                "is_weekend must match order_day (5 or 6)"
            )

        return self


# ==========================================
# 6. BASIC ENDPOINTS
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
# 7. ETA PREDICTION ENDPOINT
# ==========================================

@app.post("/predict/eta")
def predict_eta(request: ETAPredictionRequest):
    try:
        input_data = pd.DataFrame([request.model_dump()])

        prediction = float(eta_model.predict(input_data)[0])

        if not math.isfinite(prediction) or prediction <= 0:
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
# 8. CANCELLATION PREDICTION ENDPOINT
# ==========================================

@app.post("/predict/cancellation")
def predict_cancellation(request: CancellationPredictionRequest):
    try:
        input_data = pd.DataFrame([request.model_dump()])
        input_data = input_data[cancellation_features]

        probabilities = cancellation_model.predict_proba(input_data)

        if probabilities.shape != (1, 2):
            raise HTTPException(
                status_code=500,
                detail="Cancellation model returned an invalid output"
            )

        cancelled_probability = float(probabilities[0][1])

        if (
            not math.isfinite(cancelled_probability)
            or not 0 <= cancelled_probability <= 1
        ):
            raise HTTPException(
                status_code=500,
                detail="Cancellation model returned an invalid probability"
            )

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

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail="Cancellation prediction failed"
        ) from error
