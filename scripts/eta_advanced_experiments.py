
from pathlib import Path
import hashlib
import json
import sys
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import (
    ElasticNet,
    Lasso,
    LinearRegression,
    Ridge,
)
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
    RandomizedSearchCV,
    cross_validate,
    train_test_split,
)
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.features import build_features

warnings.filterwarnings("ignore")

DATA = ROOT / "data" / "processed"
OUTPUT = ROOT / "reports" / "eta_advanced"
OUTPUT.mkdir(parents=True, exist_ok=True)

TARGET = "delivery_time_min"
RANDOM_STATE = 42

print("=" * 65)
print("ETA ADVANCED EXPERIMENTS")
print("=" * 65)

# =========================================================
# 1. LOAD OFFICIAL PART A DATA AND SPLITS
# =========================================================

orders = pd.read_csv(DATA / "clean_orders.csv")

train_ids = set(
    pd.read_csv(DATA / "train_orders.csv")["order_id"]
)
test_ids = set(
    pd.read_csv(DATA / "test_orders.csv")["order_id"]
)

restaurants = pd.read_csv(
    ROOT / "data" / "restaurants.csv"
)[["restaurant_id", "avg_prep_min"]]

if train_ids & test_ids:
    raise ValueError("Train/test ID overlap detected.")

df = orders.merge(
    restaurants,
    on="restaurant_id",
    how="left",
    validate="many_to_one",
)

missing_ids = (train_ids | test_ids) - set(df["order_id"])

if missing_ids:
    raise ValueError(
        f"{len(missing_ids)} official split IDs are missing from clean data."
    )

excluded_ids = set(df["order_id"]) - (train_ids | test_ids)

print("Excluded clean records:", len(excluded_ids))

df = df[df["cancelled"] == 0].copy()

df["order_ts"] = pd.to_datetime(
    df["order_ts"], errors="coerce"
)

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
    ordered=False,
).astype(str)

df["is_peak_hour"] = (
    df["order_hour"].between(19, 21)
).astype(int)

df = df.dropna(subset=[TARGET, "order_ts"]).copy()

train_pool = df[df["order_id"].isin(train_ids)].copy()
test = df[df["order_id"].isin(test_ids)].copy()

train, validation = train_test_split(
    train_pool,
    test_size=0.25,
    random_state=RANDOM_STATE,
)

development = pd.concat(
    [train, validation]
).copy()

print("\n========== DATA SPLIT ==========")
print("Training:", len(train))
print("Validation:", len(validation))
print("Development:", len(development))
print("Untouched test:", len(test))

# =========================================================
# 2. FEATURE DEFINITIONS
# =========================================================

features = [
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

numeric = [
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

categorical = [
    "weather",
    "city",
    "time_of_day",
]

X_dev = development[features].copy()
y_dev = development[TARGET].copy()

X_test = test[features].copy()
y_test = test[TARGET].copy()

freq_counts = (
    development["restaurant_id"].value_counts().to_dict()
)

def make_preprocessor():
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    return ColumnTransformer([
        ("num", numeric_pipe, numeric),
        ("cat", categorical_pipe, categorical),
    ])

def make_pipeline(model):
    from sklearn.preprocessing import FunctionTransformer

    return Pipeline([
        (
            "feature_builder",
            FunctionTransformer(
                build_features,
                kw_args={"freq_counts": freq_counts},
                validate=False,
            ),
        ),
        ("preprocessor", make_preprocessor()),
        ("model", model),
    ])

def calculate_metrics(name, stage, actual, predicted):
    return {
        "Experiment": name,
        "Stage": stage,
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(
            mean_squared_error(actual, predicted)
        ),
        "R2": r2_score(actual, predicted),
    }

results = []

# =========================================================
# 3. CLASSICAL MODELS AND 5-FOLD CROSS VALIDATION
# =========================================================

models = {
    "Linear Regression": LinearRegression(),
    "KNN": KNeighborsRegressor(
        n_neighbors=7,
        weights="distance",
    ),
    "Ridge": Ridge(alpha=10.0),
    "Lasso": Lasso(
        alpha=0.01,
        max_iter=10000,
    ),
    "ElasticNet": ElasticNet(
        alpha=0.01,
        l1_ratio=0.5,
        max_iter=10000,
    ),
}

cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE,
)

cv_rows = []

for name, model in models.items():
    print(f"\n========== {name} ==========")

    pipeline = make_pipeline(model)

    scores = cross_validate(
        pipeline,
        X_dev,
        y_dev,
        cv=cv,
        scoring={
            "mae": "neg_mean_absolute_error",
            "r2": "r2",
        },
        n_jobs=-1,
    )

    cv_rows.append({
        "Model": name,
        "CV_MAE": -scores["test_mae"].mean(),
        "CV_MAE_STD": scores["test_mae"].std(),
        "CV_R2": scores["test_r2"].mean(),
    })

    pipeline.fit(X_dev, y_dev)

    predictions = pipeline.predict(X_test)

    results.append(
        calculate_metrics(
            name,
            "Test",
            y_test,
            predictions,
        )
    )

pd.DataFrame(cv_rows).to_csv(
    OUTPUT / "eta_cross_validation.csv",
    index=False,
)

# =========================================================
# 4. RANDOM FOREST WITH OOB SCORING
# =========================================================

print("\n========== RANDOM FOREST OOB ==========")

rf_pipeline = make_pipeline(
    RandomForestRegressor(
        n_estimators=250,
        max_features=0.8,
        min_samples_leaf=3,
        bootstrap=True,
        oob_score=True,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
)

rf_pipeline.fit(X_dev, y_dev)

rf_model = rf_pipeline.named_steps["model"]

results.append(
    calculate_metrics(
        "Random Forest OOB",
        "Test",
        y_test,
        rf_pipeline.predict(X_test),
    )
)

pd.DataFrame([{
    "Model": "Random Forest",
    "OOB_R2": rf_model.oob_score_,
    "Trees": rf_model.n_estimators,
    "Bootstrap": rf_model.bootstrap,
}]).to_csv(
    OUTPUT / "random_forest_oob.csv",
    index=False,
)

# =========================================================
# 5. RIDGE GRID SEARCH
# =========================================================

print("\n========== RIDGE GRID SEARCH ==========")

ridge_search = GridSearchCV(
    make_pipeline(Ridge()),
    {
        "model__alpha": [
            0.1, 1.0, 10.0, 50.0, 100.0
        ],
    },
    scoring="neg_mean_absolute_error",
    cv=cv,
    n_jobs=-1,
)

ridge_search.fit(X_dev, y_dev)

results.append(
    calculate_metrics(
        "Ridge GridSearch",
        "Test",
        y_test,
        ridge_search.best_estimator_.predict(X_test),
    )
)

# =========================================================
# 6. RANDOM FOREST RANDOMIZED SEARCH
# =========================================================

print("\n========== RANDOM FOREST RANDOMIZED SEARCH ==========")

rf_search = RandomizedSearchCV(
    make_pipeline(
        RandomForestRegressor(
            random_state=RANDOM_STATE,
            n_jobs=1,
            bootstrap=True,
            oob_score=True,
        )
    ),
    {
        "model__n_estimators": [150, 250, 350],
        "model__max_depth": [None, 10, 20],
        "model__min_samples_leaf": [2, 3, 5],
        "model__max_features": [0.6, 0.8, 1.0],
    },
    n_iter=8,
    scoring="neg_mean_absolute_error",
    cv=3,
    random_state=RANDOM_STATE,
    n_jobs=-1,
)

rf_search.fit(X_dev, y_dev)

results.append(
    calculate_metrics(
        "Random Forest RandomizedSearch",
        "Test",
        y_test,
        rf_search.best_estimator_.predict(X_test),
    )
)

search_report = {
    "Ridge best parameters": ridge_search.best_params_,
    "Ridge best CV MAE": -ridge_search.best_score_,
    "Random Forest best parameters": rf_search.best_params_,
    "Random Forest best CV MAE": -rf_search.best_score_,
}

(OUTPUT / "hyperparameter_search.json").write_text(
    json.dumps(search_report, indent=4),
    encoding="utf-8",
)

# =========================================================
# 7. XGBOOST WITH VALIDATION EARLY STOPPING
# =========================================================

print("\n========== XGBOOST EARLY STOPPING ==========")

# Frequency map is learned from training rows only.
train_freq = (
    train["restaurant_id"].value_counts().to_dict()
)

X_train_raw = train[features].copy()
X_val_raw = validation[features].copy()
X_test_raw = test[features].copy()

X_train_built = build_features(
    X_train_raw,
    train_freq,
)

X_val_built = build_features(
    X_val_raw,
    train_freq,
)

X_test_built = build_features(
    X_test_raw,
    train_freq,
)

xgb_preprocessor = make_preprocessor()

X_train_transformed = xgb_preprocessor.fit_transform(
    X_train_built
)

X_val_transformed = xgb_preprocessor.transform(
    X_val_built
)

X_test_transformed = xgb_preprocessor.transform(
    X_test_built
)

xgb_model = XGBRegressor(
    n_estimators=700,
    learning_rate=0.04,
    max_depth=5,
    min_child_weight=3,
    subsample=0.85,
    colsample_bytree=0.85,
    objective="reg:squarederror",
    eval_metric="rmse",
    early_stopping_rounds=40,
    tree_method="hist",
    random_state=RANDOM_STATE,
    n_jobs=-1,
)

xgb_model.fit(
    X_train_transformed,
    train[TARGET],
    eval_set=[
        (X_val_transformed, validation[TARGET])
    ],
    verbose=False,
)

xgb_predictions = xgb_model.predict(
    X_test_transformed
)

results.append(
    calculate_metrics(
        "XGBoost Early Stopping",
        "Test",
        y_test,
        xgb_predictions,
    )
)

xgb_report = {
    "Best iteration": int(xgb_model.best_iteration),
    "Best validation score": float(xgb_model.best_score),
    "Configured estimators": 700,
    "Early stopping rounds": 40,
}

(OUTPUT / "xgboost_early_stopping.json").write_text(
    json.dumps(xgb_report, indent=4),
    encoding="utf-8",
)

# =========================================================
# 8. SAVE EXPERIMENT RESULTS
# =========================================================

results_df = pd.DataFrame(results).sort_values(
    "MAE",
    ascending=True,
)

results_df.to_csv(
    OUTPUT / "eta_advanced_model_comparison.csv",
    index=False,
)

# Save a reproducibility record.
data_hash = hashlib.sha256(
    (DATA / "clean_orders.csv").read_bytes()
).hexdigest()

experiment_log = {
    "dataset": "clean_orders.csv",
    "sha256": data_hash,
    "random_state": RANDOM_STATE,
    "development_rows": len(development),
    "test_rows": len(test),
    "models": list(models.keys()),
    "experiments": [
        "5-fold cross-validation",
        "Random Forest OOB",
        "Ridge GridSearchCV",
        "Random Forest RandomizedSearchCV",
        "XGBoost early stopping",
    ],
}

(OUTPUT / "experiment_log.json").write_text(
    json.dumps(experiment_log, indent=4),
    encoding="utf-8",
)

# =========================================================
# 9. FINAL MARKDOWN REPORT
# =========================================================

report = [
    "# ETA Advanced Experiments",
    "",
    "## Dataset",
    f"- Development rows: {len(development)}",
    f"- Untouched test rows: {len(test)}",
    f"- Random state: {RANDOM_STATE}",
    f"- SHA-256: `{data_hash}`",
    "",
    "## Model comparison",
    results_df.round(4).to_markdown(index=False),
    "",
    "## Cross-validation",
    pd.DataFrame(cv_rows).round(4).to_markdown(index=False),
    "",
    "## Random Forest OOB",
    f"- OOB R2: {rf_model.oob_score_:.4f}",
    "",
    "## Ridge Grid Search",
    f"- Best parameters: `{ridge_search.best_params_}`",
    "",
    "## Random Forest Randomized Search",
    f"- Best parameters: `{rf_search.best_params_}`",
    "",
    "## XGBoost Early Stopping",
    f"- Best iteration: {xgb_model.best_iteration}",
    f"- Best validation RMSE: {xgb_model.best_score:.4f}",
    "",
    "## Artifact safety",
    "- Existing API ETA model artifacts were not modified.",
    "- All experiment outputs are saved separately.",
]

(OUTPUT / "eta_advanced_experiments.md").write_text(
    "\n".join(report),
    encoding="utf-8",
)

print("\n========== FINAL COMPARISON ==========")
print(results_df.round(4).to_string(index=False))

print("\n========== EXPERIMENTS COMPLETE ==========")
print("Output folder:", OUTPUT)
print("Existing ETA API models were not overwritten.")
