
"""
Unsupervised anomaly detection for synthetic Zomato orders.

This is a retrospective analysis: delivery_time_min is available
after an order has been completed.
"""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# ==========================================
# 1. PROJECT PATHS AND CONFIGURATION
# ==========================================

ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT_DIR / "data" / "processed" / "clean_orders.csv"
OUTPUT_DIR = ROOT_DIR / "data" / "processed"
MODEL_DIR = ROOT_DIR / "models"

OUTPUT_PATH = OUTPUT_DIR / "anomaly_detection_results.csv"
MODEL_PATH = MODEL_DIR / "anomaly_detection.joblib"

RANDOM_STATE = 42
CONTAMINATION = 0.01


# ==========================================
# 2. SELECT NUMERIC FEATURES
# ==========================================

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


# ==========================================
# 3. LOAD AND VALIDATE DATA
# ==========================================

if not DATA_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

df = pd.read_csv(DATA_PATH)

missing_columns = [
    column for column in FEATURES if column not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Required feature columns missing: {missing_columns}"
    )

if df[FEATURES].isnull().any().any():
    raise ValueError("Missing values found in selected features.")

X = df[FEATURES].copy()

print("Dataset loaded successfully.")
print("Dataset shape:", df.shape)
print("Features used:", len(FEATURES))


# ==========================================
# 4. BUILD ISOLATION FOREST PIPELINE
# ==========================================

pipeline = Pipeline([
    ("scaler", StandardScaler()),
    (
        "isolation_forest",
        IsolationForest(
            n_estimators=200,
            contamination=CONTAMINATION,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    ),
])


# ==========================================
# 5. TRAIN ANOMALY DETECTION MODEL
# ==========================================

pipeline.fit(X)

predictions = pipeline.predict(X)

# Higher score means more unusual.
anomaly_scores = -pipeline.decision_function(X)


# ==========================================
# 6. CREATE ANOMALY RESULTS
# ==========================================

results = pd.DataFrame({
    "order_id": df["order_id"],
    "anomaly_score": anomaly_scores,
    "anomaly_label": predictions,
})

results["anomaly_flag"] = (
    results["anomaly_label"] == -1
).astype(int)

results["anomaly_label"] = results["anomaly_label"].map({
    1: "Normal",
    -1: "Anomaly",
})

results = results.sort_values(
    "anomaly_score",
    ascending=False,
)


# ==========================================
# 7. SAVE RESULTS AND MODEL
# ==========================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

results.to_csv(OUTPUT_PATH, index=False)

model_artifact = {
    "pipeline": pipeline,
    "features": FEATURES,
    "contamination": CONTAMINATION,
    "random_state": RANDOM_STATE,
}

joblib.dump(model_artifact, MODEL_PATH)


# ==========================================
# 8. DISPLAY SUMMARY
# ==========================================

anomaly_count = int(results["anomaly_flag"].sum())
normal_count = len(results) - anomaly_count

print("\n========== ANOMALY DETECTION SUMMARY ==========")
print("Total orders:", len(results))
print("Normal orders:", normal_count)
print("Anomalous orders:", anomaly_count)
print(
    "Anomaly percentage:",
    round(anomaly_count / len(results) * 100, 2),
    "%",
)

print("\nTop 10 unusual orders:")
print(results.head(10).to_string(index=False))

print("\nSaved results:", OUTPUT_PATH)
print("Saved model:", MODEL_PATH)
