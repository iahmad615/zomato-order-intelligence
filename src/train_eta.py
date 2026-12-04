
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ==========================================
# STEP 1: PROJECT PATHS AND DATA LOADING
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

ORDERS_PATH = BASE_DIR / "data" / "processed" / "clean_orders.csv"
RESTAURANTS_PATH = BASE_DIR / "data" / "restaurants.csv"

orders = pd.read_csv(ORDERS_PATH)
restaurants = pd.read_csv(RESTAURANTS_PATH)

print("========== ETA MODEL TRAINING ==========")


# ==========================================
# STEP 2: MERGE RESTAURANT INFORMATION
# ==========================================

restaurant_features = restaurants[
    ["restaurant_id", "avg_prep_min"]
]

df = orders.merge(
    restaurant_features,
    on="restaurant_id",
    how="left",
    validate="many_to_one"
)

print("\nMerged Dataset Shape:", df.shape)
print("Missing Restaurant Prep Values:", df["avg_prep_min"].isnull().sum())


# ==========================================
# STEP 3: KEEP COMPLETED ORDERS
# ==========================================

df = df[df["cancelled"] == 0].copy()

print("\nCompleted Orders:", len(df))


# ==========================================
# STEP 4: CREATE PEAK HOUR FEATURE
# ==========================================

df["is_peak_hour"] = (
    (df["order_hour"] >= 19) &
    (df["order_hour"] <= 21)
).astype(int)


# ==========================================
# STEP 5: DEFINE FEATURES AND TARGET
# ==========================================

feature_columns = [
    "distance_km",
    "avg_prep_min",
    "weather",
    "city",
    "order_hour",
    "is_peak_hour",
    "items",
    "order_day",
    "is_weekend",
    "order_month",
    "time_of_day"
]

target_column = "delivery_time_min"

X = df[feature_columns].copy()
y = df[target_column].copy()

numerical_features = [
    "distance_km",
    "avg_prep_min",
    "order_hour",
    "is_peak_hour",
    "items",
    "order_day",
    "is_weekend",
    "order_month"
]

categorical_features = [
    "weather",
    "city",
    "time_of_day"
]

print("\nFeature Count:", len(feature_columns))
print("Target:", target_column)


# ==========================================
# STEP 6: TRAIN / VALIDATION / TEST SPLIT
# ==========================================

X_temp, X_test, y_temp, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

X_train, X_val, y_train, y_val = train_test_split(
    X_temp,
    y_temp,
    test_size=0.25,
    random_state=42
)

print("\nTraining Shape:", X_train.shape)
print("Validation Shape:", X_val.shape)
print("Testing Shape:", X_test.shape)


# ==========================================
# STEP 7: PREPROCESSING
# ==========================================

numerical_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]
)

categorical_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numerical_pipeline, numerical_features),
        ("cat", categorical_pipeline, categorical_features)
    ]
)


# ==========================================
# STEP 8: DEFINE MODELS
# ==========================================

models = {
    "Dummy Baseline": DummyRegressor(strategy="mean"),

    "Linear Regression": LinearRegression(),

    "Random Forest": RandomForestRegressor(
        n_estimators=300,
        max_features=0.8,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1
    )
}


# ==========================================
# STEP 9: TRAIN AND VALIDATE MODELS
# ==========================================

validation_results = []

for model_name, model in models.items():

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model)
        ]
    )

    pipeline.fit(X_train, y_train)

    val_predictions = pipeline.predict(X_val)

    mae = mean_absolute_error(y_val, val_predictions)

    rmse = np.sqrt(mean_squared_error(y_val, val_predictions))

    r2 = r2_score(y_val, val_predictions)

    validation_results.append({
        "Model": model_name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })

    print(f"\n{model_name}")
    print("Validation MAE:", round(mae, 3))
    print("Validation RMSE:", round(rmse, 3))
    print("Validation R2:", round(r2, 3))


# ==========================================
# STEP 10: MODEL COMPARISON
# ==========================================

comparison_df = pd.DataFrame(validation_results)

comparison_df = comparison_df.sort_values(
    by="MAE",
    ascending=True
)

print("\n========== VALIDATION MODEL COMPARISON ==========")
print(comparison_df.to_string(index=False))


# ==========================================
# STEP 11: SELECT BEST MODEL
# ==========================================

best_model_name = comparison_df.iloc[0]["Model"]

print("\nBest Model Based on Validation MAE:", best_model_name)


print("\n========== VALIDATION COMPLETED ==========")

# ==========================================
# STEP 12: FINAL TEST SET EVALUATION
# ==========================================

best_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", models[best_model_name])
    ]
)

# Train the selected model on training + validation data
X_train_full = pd.concat([X_train, X_val])
y_train_full = pd.concat([y_train, y_val])

best_pipeline.fit(X_train_full, y_train_full)

# Evaluate once on untouched test data
test_predictions = best_pipeline.predict(X_test)

test_mae = mean_absolute_error(y_test, test_predictions)

test_rmse = np.sqrt(
    mean_squared_error(y_test, test_predictions)
)

test_r2 = r2_score(y_test, test_predictions)

print("\n========== FINAL TEST RESULTS ==========")
print("Selected Model:", best_model_name)
print("Test MAE:", round(test_mae, 3))
print("Test RMSE:", round(test_rmse, 3))
print("Test R2:", round(test_r2, 3))

print("\n========== ETA MODEL EVALUATION COMPLETED ==========")
# ==========================================
# SAVE SCENARIO A MODEL
# ==========================================

MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

scenario_a_model_path = MODEL_DIR / "eta_order_placement.joblib"

joblib.dump(best_pipeline, scenario_a_model_path)

print("\nScenario A model saved successfully!")
print("Saved Path:", scenario_a_model_path)
# ==========================================
# SCENARIO B: UPDATED ETA MODEL
# ==========================================

print("\n========== SCENARIO B: UPDATED ETA ==========")

# Add actual preparation time and rider workload
scenario_b_features = feature_columns + [
    "prep_time_min",
    "rider_load"
]

X_b = df[scenario_b_features].copy()
y_b = df[target_column].copy()

numerical_features_b = numerical_features + [
    "prep_time_min",
    "rider_load"
]

categorical_features_b = categorical_features.copy()


# ==========================================
# TRAIN / VALIDATION / TEST SPLIT
# ==========================================

X_b_temp, X_b_test, y_b_temp, y_b_test = train_test_split(
    X_b,
    y_b,
    test_size=0.20,
    random_state=42
)

X_b_train, X_b_val, y_b_train, y_b_val = train_test_split(
    X_b_temp,
    y_b_temp,
    test_size=0.25,
    random_state=42
)

print("\nScenario B Feature Count:", len(scenario_b_features))
print("Training Shape:", X_b_train.shape)
print("Validation Shape:", X_b_val.shape)
print("Testing Shape:", X_b_test.shape)


# ==========================================
# PREPROCESSING
# ==========================================

numerical_pipeline_b = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]
)

categorical_pipeline_b = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]
)

preprocessor_b = ColumnTransformer(
    transformers=[
        ("num", numerical_pipeline_b, numerical_features_b),
        ("cat", categorical_pipeline_b, categorical_features_b)
    ]
)


# ==========================================
# TRAIN AND VALIDATE MODELS
# ==========================================

models_b = {
    "Dummy Baseline": DummyRegressor(strategy="mean"),

    "Linear Regression": LinearRegression(),

    "Random Forest": RandomForestRegressor(
        n_estimators=300,
        max_features=0.8,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1
    )
}

validation_results_b = []

for model_name, model in models_b.items():

    pipeline_b = Pipeline(
        steps=[
            ("preprocessor", preprocessor_b),
            ("model", model)
        ]
    )

    pipeline_b.fit(X_b_train, y_b_train)

    predictions_b = pipeline_b.predict(X_b_val)

    mae_b = mean_absolute_error(y_b_val, predictions_b)

    rmse_b = np.sqrt(
        mean_squared_error(y_b_val, predictions_b)
    )

    r2_b = r2_score(y_b_val, predictions_b)

    validation_results_b.append({
        "Model": model_name,
        "MAE": mae_b,
        "RMSE": rmse_b,
        "R2": r2_b
    })

    print(f"\n{model_name}")
    print("Validation MAE:", round(mae_b, 3))
    print("Validation RMSE:", round(rmse_b, 3))
    print("Validation R2:", round(r2_b, 3))


# ==========================================
# SELECT BEST MODEL
# ==========================================

comparison_b = pd.DataFrame(validation_results_b)

comparison_b = comparison_b.sort_values(
    by="MAE",
    ascending=True
)

print("\n========== SCENARIO B COMPARISON ==========")
print(comparison_b.to_string(index=False))

best_model_b = comparison_b.iloc[0]["Model"]

print("\nBest Scenario B Model:", best_model_b)


# ==========================================
# FINAL TEST EVALUATION
# ==========================================

X_b_train_full = pd.concat([X_b_train, X_b_val])
y_b_train_full = pd.concat([y_b_train, y_b_val])

final_pipeline_b = Pipeline(
    steps=[
        ("preprocessor", preprocessor_b),
        ("model", models_b[best_model_b])
    ]
)

final_pipeline_b.fit(X_b_train_full, y_b_train_full)

test_predictions_b = final_pipeline_b.predict(X_b_test)

test_mae_b = mean_absolute_error(
    y_b_test, test_predictions_b
)

test_rmse_b = np.sqrt(
    mean_squared_error(y_b_test, test_predictions_b)
)

test_r2_b = r2_score(
    y_b_test, test_predictions_b
)

print("\n========== SCENARIO B FINAL TEST RESULTS ==========")
print("Selected Model:", best_model_b)
print("Test MAE:", round(test_mae_b, 3))
print("Test RMSE:", round(test_rmse_b, 3))
print("Test R2:", round(test_r2_b, 3))

print("\n========== SCENARIO B COMPLETED ==========")
# ==========================================
# SAVE SCENARIO B MODEL
# ==========================================

scenario_b_model_path = MODEL_DIR / "eta_updated.joblib"

joblib.dump(final_pipeline_b, scenario_b_model_path)

print("\nScenario B model saved successfully!")
print("Saved Path:", scenario_b_model_path)