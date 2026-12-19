
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    StandardScaler,
)

from src.features import build_features
from xgboost import XGBRegressor


# =========================================================
# STEP 1: PATHS AND CONFIGURATION
# =========================================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"

ORDERS_PATH = DATA_DIR / "clean_orders.csv"
PART_A_TRAIN_PATH = DATA_DIR / "train_orders.csv"
PART_A_TEST_PATH = DATA_DIR / "test_orders.csv"
RESTAURANTS_PATH = BASE_DIR / "data" / "restaurants.csv"

MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "docs" / "partB"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
TARGET_COLUMN = "delivery_time_min"

print("=" * 65)
print("PART B - ETA MODEL TRAINING")
print("=" * 65)


# =========================================================
# STEP 2: LOAD PART A OFFICIAL SPLITS
# =========================================================

orders = pd.read_csv(ORDERS_PATH)
part_a_train = pd.read_csv(PART_A_TRAIN_PATH)
part_a_test = pd.read_csv(PART_A_TEST_PATH)
restaurants = pd.read_csv(RESTAURANTS_PATH)

train_ids = set(part_a_train["order_id"])
test_ids = set(part_a_test["order_id"])

if train_ids & test_ids:
    raise ValueError("Part A train/test IDs overlap.")

part_a_ids = train_ids | test_ids
clean_ids = set(orders["order_id"])

missing_ids = part_a_ids - clean_ids

if missing_ids:
    raise ValueError(
        f"{len(missing_ids)} Part A order IDs are missing from clean_orders.csv."
    )

excluded_ids = clean_ids - part_a_ids

print("\n========== PART A SPLIT AUDIT ==========")
print("Part A training IDs:", len(train_ids))
print("Part A testing IDs:", len(test_ids))
print("Part A total IDs:", len(part_a_ids))
print("Clean dataset IDs:", len(clean_ids))
print("Records excluded from Part B:", len(excluded_ids))


# =========================================================
# STEP 3: MERGE RESTAURANT FEATURES
# =========================================================

restaurant_features = restaurants[
    ["restaurant_id", "avg_prep_min"]
].copy()

df = orders.merge(
    restaurant_features,
    on="restaurant_id",
    how="left",
    validate="many_to_one"
)

print("\nMerged dataset:", df.shape)
print("Missing restaurant prep values:", df["avg_prep_min"].isna().sum())


# =========================================================
# STEP 4: USE ONLY PART A ORDERS
# =========================================================

df = df[df["order_id"].isin(part_a_ids)].copy()

if set(df["order_id"]) != part_a_ids:
    raise ValueError("Part B dataset does not match Part A order IDs.")

df = df[df["cancelled"] == 0].copy()

df["order_ts"] = pd.to_datetime(df["order_ts"], errors="coerce")

df["order_hour"] = df["order_ts"].dt.hour
df["order_day"] = df["order_ts"].dt.day
df["order_month"] = df["order_ts"].dt.month

df["is_weekend"] = (
    df["order_ts"].dt.dayofweek >= 5
).astype(int)

df["time_of_day"] = pd.cut(
    df["order_hour"],
    bins=[-1, 5, 11, 16, 20, 23],
    labels=["Night", "Morning", "Afternoon", "Evening", "Night"],
    ordered=False
).astype(str)

df["is_peak_hour"] = (
    (df["order_hour"] >= 19) &
    (df["order_hour"] <= 21)
).astype(int)

df = df.dropna(subset=[TARGET_COLUMN, "order_ts"]).copy()

eta_train_pool = df[df["order_id"].isin(train_ids)].copy()
eta_test = df[df["order_id"].isin(test_ids)].copy()

if eta_train_pool.empty or eta_test.empty:
    raise ValueError("ETA train or test partition is empty.")

eta_train, eta_val = train_test_split(
    eta_train_pool,
    test_size=0.25,
    random_state=RANDOM_STATE
)

print("\n========== ETA DATA SPLIT ==========")
print("Part A train completed orders:", len(eta_train_pool))
print("ETA training rows:", len(eta_train))
print("ETA validation rows:", len(eta_val))
print("Part A test completed orders:", len(eta_test))

eta_train_ids = set(eta_train["order_id"])
eta_val_ids = set(eta_val["order_id"])
eta_test_ids = set(eta_test["order_id"])

assert not (eta_train_ids & eta_val_ids)
assert not (eta_train_ids & eta_test_ids)
assert not (eta_val_ids & eta_test_ids)

assert eta_train_ids | eta_val_ids == set(eta_train_pool["order_id"])
assert eta_test_ids == set(eta_test["order_id"])

print("ETA split ID overlap check: PASSED")


# =========================================================
# STEP 5: COMMON FEATURE DEFINITIONS
# =========================================================

base_features = [
    "restaurant_id",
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
    "time_of_day",
]

base_numerical = [
    "distance_km",
    "avg_prep_min",
    "order_hour",
    "is_peak_hour",
    "items",
    "order_day",
    "is_weekend",
    "order_month",
    "restaurant_frequency",
]

categorical_features = [
    "weather",
    "city",
    "time_of_day",
]


# =========================================================
# STEP 6: MODEL FACTORIES
# =========================================================

def create_models():
    return {
        "Dummy Baseline": DummyRegressor(strategy="mean"),

        "Linear Regression": LinearRegression(),

        "Random Forest": RandomForestRegressor(
            n_estimators=300,
            max_features=0.8,
            min_samples_leaf=3,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),

        "XGBoost": XGBRegressor(
            n_estimators=400,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="reg:squarederror",
            eval_metric="rmse",
            tree_method="hist",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }


def create_preprocessor(numerical_features):
    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    return ColumnTransformer([
        ("num", numerical_pipeline, numerical_features),
        ("cat", categorical_pipeline, categorical_features),
    ])


def create_pipeline(model, numerical_features, freq_counts):
    """Create complete feature-building and model pipeline."""
    return Pipeline([
        (
            "feature_builder",
            FunctionTransformer(
                build_features,
                kw_args={"freq_counts": freq_counts},
                validate=False,
            ),
        ),
        (
            "preprocessor",
            create_preprocessor(numerical_features),
        ),
        ("model", model),
    ])


# =========================================================
# STEP 7: SCENARIO TRAINING FUNCTION
# =========================================================

def run_scenario(
    scenario_name,
    feature_columns,
    numerical_features,
    model_filename,
):
    print("\n" + "=" * 60)
    print(scenario_name)
    print("=" * 60)

    X_train = eta_train[feature_columns].copy()
    y_train = eta_train[TARGET_COLUMN].copy()

    X_val = eta_val[feature_columns].copy()
    y_val = eta_val[TARGET_COLUMN].copy()

    X_test = eta_test[feature_columns].copy()
    y_test = eta_test[TARGET_COLUMN].copy()

    print("Features:", len(feature_columns))
    print("Train:", X_train.shape)
    print("Validation:", X_val.shape)
    print("Test:", X_test.shape)

    freq_counts = X_train["restaurant_id"].value_counts().to_dict()

    validation_results = []

    for model_name, model in create_models().items():
        print(f"\nTraining {model_name}...")

        pipeline = create_pipeline(
            model,
            numerical_features,
            freq_counts,
        )

        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_val)

        mae = mean_absolute_error(y_val, predictions)
        rmse = np.sqrt(mean_squared_error(y_val, predictions))
        r2 = r2_score(y_val, predictions)

        validation_results.append({
            "Scenario": scenario_name,
            "Model": model_name,
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2,
        })

        print("Validation MAE:", round(mae, 3))
        print("Validation RMSE:", round(rmse, 3))
        print("Validation R2:", round(r2, 4))

    comparison = pd.DataFrame(validation_results)
    comparison = comparison.sort_values("MAE", ascending=True)

    print("\n========== VALIDATION COMPARISON ==========")
    print(comparison.round(4).to_string(index=False))

    comparison.to_csv(
        REPORT_DIR / f"{model_filename}_comparison.csv",
        index=False,
    )

    best_model_name = comparison.iloc[0]["Model"]
    print("\nSelected model:", best_model_name)

    # Final training uses training + validation only.
    X_train_full = pd.concat([X_train, X_val], axis=0)
    y_train_full = pd.concat([y_train, y_val], axis=0)

    final_freq_counts = (
        X_train_full["restaurant_id"].value_counts().to_dict()
    )

    final_pipeline = create_pipeline(
        create_models()[best_model_name],
        numerical_features,
        final_freq_counts,
    )

    final_pipeline.fit(X_train_full, y_train_full)

    # Final test evaluation.
    test_predictions = final_pipeline.predict(X_test)

    test_mae = mean_absolute_error(y_test, test_predictions)
    test_rmse = np.sqrt(mean_squared_error(y_test, test_predictions))
    test_r2 = r2_score(y_test, test_predictions)

    print("\n========== FINAL TEST RESULTS ==========")
    print("Scenario:", scenario_name)
    print("Selected model:", best_model_name)
    print("Test MAE:", round(test_mae, 3))
    print("Test RMSE:", round(test_rmse, 3))
    print("Test R2:", round(test_r2, 4))

    # Preserve existing model output paths.
    model_path = MODEL_DIR / model_filename
    joblib.dump(final_pipeline, model_path)

    print("\nModel saved:", model_path)

    if best_model_name == "XGBoost":
        fitted_model = final_pipeline.named_steps["model"]

        transformed_names = (
            final_pipeline
            .named_steps["preprocessor"]
            .get_feature_names_out()
        )

        importance = pd.DataFrame({
            "Feature": transformed_names,
            "Importance": fitted_model.feature_importances_,
        }).sort_values("Importance", ascending=False)

        importance.to_csv(
            REPORT_DIR / f"{model_filename}_feature_importance.csv",
            index=False,
        )

        top_features = importance.head(15).sort_values("Importance")

        plt.figure(figsize=(10, 7))
        plt.barh(
            top_features["Feature"],
            top_features["Importance"],
        )
        plt.title(f"{scenario_name} - XGBoost Feature Importance")
        plt.xlabel("Importance")
        plt.tight_layout()

        plt.savefig(
            REPORT_DIR / f"{model_filename}_feature_importance.png",
            dpi=200,
        )
        plt.close()

    return {
        "Scenario": scenario_name,
        "Selected Model": best_model_name,
        "Test MAE": test_mae,
        "Test RMSE": test_rmse,
        "Test R2": test_r2,
        "Features": len(feature_columns) + 1,
        "Train Rows": len(X_train),
        "Validation Rows": len(X_val),
        "Test Rows": len(X_test),
        "Model Path": str(model_path),
    }


# =========================================================
# STEP 8: SCENARIO A - ORDER PLACEMENT ETA
# =========================================================

scenario_a_results = run_scenario(
    scenario_name="Scenario A - Order Placement ETA",
    feature_columns=base_features,
    numerical_features=base_numerical,
    model_filename="eta_order_placement.joblib",
)


# =========================================================
# STEP 9: SCENARIO B - UPDATED ETA
# =========================================================

scenario_b_features = base_features + [
    "prep_time_min",
    "rider_load",
]

scenario_b_numerical = base_numerical + [
    "prep_time_min",
    "rider_load",
]

scenario_b_results = run_scenario(
    scenario_name="Scenario B - Updated ETA",
    feature_columns=scenario_b_features,
    numerical_features=scenario_b_numerical,
    model_filename="eta_updated.joblib",
)


# =========================================================
# STEP 10: FINAL SCENARIO COMPARISON
# =========================================================

scenario_comparison = pd.DataFrame([
    scenario_a_results,
    scenario_b_results,
])

print("\n========== FINAL SCENARIO COMPARISON ==========")
print(scenario_comparison.to_string(index=False))

scenario_comparison.to_csv(
    REPORT_DIR / "eta_scenario_comparison.csv",
    index=False,
)

print("\n========== ETA TRAINING COMPLETED ==========")
