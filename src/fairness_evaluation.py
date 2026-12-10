
from pathlib import Path

import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = BASE_DIR / "data" / "processed" / "clean_orders.csv"
MODEL_PATH = BASE_DIR / "models" / "cancellation_model.joblib"
OUTPUT_PATH = BASE_DIR / "data" / "processed" / "fairness_city_report.csv"


# ==========================================
# 2. LOAD DATA AND SAVED MODEL
# ==========================================

df = pd.read_csv(DATA_PATH)

artifact = joblib.load(MODEL_PATH)

pipeline = artifact["pipeline"]
threshold = artifact["threshold"]
feature_columns = artifact["feature_columns"]

X = df[feature_columns].copy()
y = df["cancelled"].copy()


# ==========================================
# 3. REPRODUCE ORIGINAL TRAIN-TEST SPLIT
# ==========================================

X_temp, X_test, y_temp, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_temp,
    y_temp,
    test_size=0.25,
    random_state=42,
    stratify=y_temp
)


# ==========================================
# 4. GENERATE TEST PREDICTIONS
# ==========================================

probabilities = pipeline.predict_proba(X_test)[:, 1]

predictions = (probabilities >= threshold).astype(int)


# ==========================================
# 5. CALCULATE CITY-WISE FAIRNESS METRICS
# ==========================================

results = []

for city in sorted(X_test["city"].unique()):

    city_mask = X_test["city"] == city

    actual = y_test.loc[city_mask]
    predicted = predictions[city_mask.to_numpy()]

    true_negative = (
        ((actual.to_numpy() == 0) & (predicted == 0)).sum()
    )

    false_positive = (
        ((actual.to_numpy() == 0) & (predicted == 1)).sum()
    )

    false_negative = (
        ((actual.to_numpy() == 1) & (predicted == 0)).sum()
    )

    true_positive = (
        ((actual.to_numpy() == 1) & (predicted == 1)).sum()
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

    results.append({
        "city": city,
        "sample_count": len(actual),
        "actual_cancelled": int(actual.sum()),
        "actual_cancellation_rate": round(actual.mean(), 4),
        "predicted_cancelled": int(predicted.sum()),
        "accuracy": round(
            accuracy_score(actual, predicted), 4
        ),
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
        "false_negative_rate": round(false_negative_rate, 4)
    })


# ==========================================
# 6. SAVE FAIRNESS REPORT
# ==========================================

fairness_report = pd.DataFrame(results)

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

fairness_report.to_csv(
    OUTPUT_PATH,
    index=False
)


# ==========================================
# 7. DISPLAY RESULTS
# ==========================================

print("\n========== FAIRNESS EVALUATION ==========")

print("Training records:", len(X_train))
print("Validation records:", len(X_val))
print("Testing records:", len(X_test))
print("Decision threshold:", threshold)

print("\n========== CITY-WISE PERFORMANCE ==========")

print(fairness_report.to_string(index=False))

print("\nReport saved:", OUTPUT_PATH)
