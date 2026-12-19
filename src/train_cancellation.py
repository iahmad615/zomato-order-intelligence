
from pathlib import Path
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from imblearn.over_sampling import ADASYN, SMOTE

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from xgboost import XGBClassifier


# =========================================================
# STEP 1: PATHS AND CONFIGURATION
# =========================================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"

DATA_PATH = DATA_DIR / "clean_orders.csv"
PART_A_TRAIN_PATH = DATA_DIR / "train_orders.csv"
PART_A_TEST_PATH = DATA_DIR / "test_orders.csv"

MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "docs" / "partB"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

FALSE_NEGATIVE_COST_INR = 120
FALSE_POSITIVE_COST_INR = 15

print("=" * 65)
print("PART B — CANCELLATION MODEL TRAINING")
print("=" * 65)


# =========================================================
# STEP 2: LOAD PART A OFFICIAL SPLITS
# =========================================================

df = pd.read_csv(DATA_PATH)
part_a_train = pd.read_csv(PART_A_TRAIN_PATH)
part_a_test = pd.read_csv(PART_A_TEST_PATH)

train_ids = set(part_a_train["order_id"])
test_ids = set(part_a_test["order_id"])

if train_ids & test_ids:
    raise ValueError("Part A train/test IDs overlap.")

part_a_ids = train_ids | test_ids
clean_ids = set(df["order_id"])

if part_a_ids - clean_ids:
    raise ValueError("Some Part A IDs are missing from clean_orders.csv.")

excluded_ids = clean_ids - part_a_ids

print("\n========== PART A SPLIT AUDIT ==========")
print("Part A training IDs:", len(train_ids))
print("Part A testing IDs:", len(test_ids))
print("Part A total IDs:", len(part_a_ids))
print("Clean dataset IDs:", len(clean_ids))
print("Records excluded from Part B:", len(excluded_ids))

# Only official Part A orders are allowed in Part B.
df = df[df["order_id"].isin(part_a_ids)].copy()

if set(df["order_id"]) != part_a_ids:
    raise ValueError("Cancellation data does not match Part A IDs.")


# =========================================================
# STEP 3: FEATURES AND TARGET
# =========================================================

feature_columns = [
    "city",
    "items",
    "order_value_inr",
    "distance_km",
    "weather",
    "payment_mode",
    "promo_used",
    "order_hour",
    "order_day",
    "is_weekend",
    "order_month",
    "time_of_day"
]

numerical_features = [
    "items",
    "order_value_inr",
    "distance_km",
    "promo_used",
    "order_hour",
    "order_day",
    "is_weekend",
    "order_month"
]

categorical_features = [
    "city",
    "weather",
    "payment_mode",
    "time_of_day"
]

required_columns = (
    feature_columns + ["cancelled", "order_id"]
)

missing_columns = [
    column for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Required columns missing: {missing_columns}"
    )


# =========================================================
# STEP 4: PART A TRAIN / VALIDATION / TEST SPLIT
# =========================================================

train_pool = df[
    df["order_id"].isin(train_ids)
].copy()

test_df = df[
    df["order_id"].isin(test_ids)
].copy()

# Validation is created only from Part A training data.
train_df, val_df = train_test_split(
    train_pool,
    test_size=0.25,
    random_state=RANDOM_STATE,
    stratify=train_pool["cancelled"]
)

X_train = train_df[feature_columns].copy()
y_train = train_df["cancelled"].astype(int).copy()

X_val = val_df[feature_columns].copy()
y_val = val_df["cancelled"].astype(int).copy()

X_test = test_df[feature_columns].copy()
y_test = test_df["cancelled"].astype(int).copy()

train_order_ids = train_df["order_id"].to_numpy()
val_order_ids = val_df["order_id"].to_numpy()
test_order_ids = test_df["order_id"].to_numpy()

# Verify split isolation.
assert not (set(train_order_ids) & set(val_order_ids))
assert not (set(train_order_ids) & set(test_order_ids))
assert not (set(val_order_ids) & set(test_order_ids))

assert set(test_order_ids) == test_ids

print("\n========== DATA SPLIT ==========")
print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Testing:", X_test.shape)

print("Train cancellation rate:", round(y_train.mean(), 4))
print("Validation cancellation rate:", round(y_val.mean(), 4))
print("Test cancellation rate:", round(y_test.mean(), 4))

print("Training cancellations:", int(y_train.sum()))
print("Validation cancellations:", int(y_val.sum()))
print("Test cancellations:", int(y_test.sum()))

print("Split ID overlap check: PASSED")


# =========================================================
# STEP 5: SAVE SHARED SPLIT IDS FOR NEURAL CHALLENGER
# =========================================================

split_ids = pd.concat([
    pd.DataFrame({
        "order_id": train_order_ids,
        "split": "train"
    }),
    pd.DataFrame({
        "order_id": val_order_ids,
        "split": "validation"
    }),
    pd.DataFrame({
        "order_id": test_order_ids,
        "split": "test"
    })
], ignore_index=True)

split_path = REPORT_DIR / "cancellation_split_ids.csv"
split_ids.to_csv(split_path, index=False)

print("\nShared split IDs saved:", split_path)


# =========================================================
# STEP 6: PREPROCESSING
# =========================================================

def create_preprocessor():

    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    return ColumnTransformer([
        ("num", numerical_pipeline, numerical_features),
        ("cat", categorical_pipeline, categorical_features)
    ])


preprocessor = create_preprocessor()

X_train_processed = preprocessor.fit_transform(X_train)
X_val_processed = preprocessor.transform(X_val)

print("\nProcessed training shape:", X_train_processed.shape)


# =========================================================
# STEP 7: MODEL DEFINITIONS
# =========================================================

def create_xgboost():

    return XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        min_child_weight=2,
        reg_lambda=1.0,
        eval_metric="logloss",
        tree_method="hist",
        random_state=RANDOM_STATE,
        n_jobs=-1
    )


def create_random_forest():

    return RandomForestClassifier(
        n_estimators=300,
        max_features="sqrt",
        min_samples_leaf=3,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1
    )


def create_logistic():

    return LogisticRegression(
        max_iter=1500,
        class_weight="balanced",
        random_state=RANDOM_STATE
    )


# =========================================================
# STEP 8: BASELINE AND MODEL COMPARISON
# =========================================================

candidate_models = {
    "Logistic Regression": create_logistic(),
    "Random Forest": create_random_forest(),
    "XGBoost": create_xgboost()
}

validation_results = []
validation_probabilities = {}

baseline = DummyClassifier(strategy="most_frequent")
baseline.fit(X_train_processed, y_train)

baseline_probabilities = baseline.predict_proba(
    X_val_processed
)[:, 1]

baseline_predictions = (
    baseline_probabilities >= 0.5
).astype(int)

validation_results.append({
    "Model": "Dummy Baseline",
    "Sampling": "None",
    "Average Precision": average_precision_score(
        y_val, baseline_probabilities
    ),
    "ROC-AUC": roc_auc_score(
        y_val, baseline_probabilities
    ),
    "Accuracy": accuracy_score(
        y_val, baseline_predictions
    ),
    "F1": f1_score(
        y_val, baseline_predictions,
        zero_division=0
    )
})

validation_probabilities["Dummy Baseline"] = (
    baseline_probabilities
)

for model_name, model in candidate_models.items():

    print(f"\n========== {model_name} ==========")

    model.fit(X_train_processed, y_train)

    probabilities = model.predict_proba(
        X_val_processed
    )[:, 1]

    predictions = (
        probabilities >= 0.5
    ).astype(int)

    validation_probabilities[model_name] = probabilities

    validation_results.append({
        "Model": model_name,
        "Sampling": "None",
        "Average Precision": average_precision_score(
            y_val, probabilities
        ),
        "ROC-AUC": roc_auc_score(
            y_val, probabilities
        ),
        "Accuracy": accuracy_score(
            y_val, predictions
        ),
        "F1": f1_score(
            y_val, predictions,
            zero_division=0
        )
    })

    print(
        "Validation AP:",
        round(average_precision_score(y_val, probabilities), 4)
    )

    print(
        "Validation ROC-AUC:",
        round(roc_auc_score(y_val, probabilities), 4)
    )


# =========================================================
# STEP 9: SMOTE AND ADASYN
# =========================================================

sampling_methods = {
    "SMOTE": SMOTE(random_state=RANDOM_STATE),
    "ADASYN": ADASYN(random_state=RANDOM_STATE)
}

for sampling_name, sampler in sampling_methods.items():

    print(f"\n========== {sampling_name} ==========")

    try:
        X_resampled, y_resampled = sampler.fit_resample(
            X_train_processed,
            y_train
        )

        print(
            "Before sampling:",
            pd.Series(y_train).value_counts().to_dict()
        )

        print(
            "After sampling:",
            pd.Series(y_resampled).value_counts().to_dict()
        )

        sampled_model = create_xgboost()
        sampled_model.fit(X_resampled, y_resampled)

        probabilities = sampled_model.predict_proba(
            X_val_processed
        )[:, 1]

        predictions = (
            probabilities >= 0.5
        ).astype(int)

        model_key = f"{sampling_name} + XGBoost"

        validation_probabilities[model_key] = probabilities

        validation_results.append({
            "Model": model_key,
            "Sampling": sampling_name,
            "Average Precision": average_precision_score(
                y_val, probabilities
            ),
            "ROC-AUC": roc_auc_score(
                y_val, probabilities
            ),
            "Accuracy": accuracy_score(
                y_val, predictions
            ),
            "F1": f1_score(
                y_val, predictions,
                zero_division=0
            )
        })

        print(
            "Validation AP:",
            round(average_precision_score(y_val, probabilities), 4)
        )

        print(
            "Validation ROC-AUC:",
            round(roc_auc_score(y_val, probabilities), 4)
        )

    except Exception as exc:
        warnings.warn(
            f"{sampling_name} could not be evaluated: {exc}"
        )


# =========================================================
# STEP 10: VALIDATION MODEL COMPARISON
# =========================================================

comparison_df = pd.DataFrame(validation_results)

comparison_df = comparison_df.sort_values(
    "Average Precision",
    ascending=False
)

print("\n========== VALIDATION MODEL COMPARISON ==========")
print(comparison_df.round(4).to_string(index=False))

comparison_df.to_csv(
    REPORT_DIR / "cancellation_model_comparison.csv",
    index=False
)

best_model_name = comparison_df.iloc[0]["Model"]

print("\nSelected model:", best_model_name)


# =========================================================
# STEP 11: THRESHOLD TUNING ON VALIDATION ONLY
# =========================================================

selected_val_probabilities = (
    validation_probabilities[best_model_name]
)

threshold_results = []

for threshold in np.arange(0.10, 0.81, 0.05):

    predictions = (
        selected_val_probabilities >= threshold
    ).astype(int)

    threshold_results.append({
        "Threshold": round(float(threshold), 2),
        "Precision": precision_score(
            y_val, predictions,
            zero_division=0
        ),
        "Recall": recall_score(
            y_val, predictions,
            zero_division=0
        ),
        "F1": f1_score(
            y_val, predictions,
            zero_division=0
        )
    })

threshold_df = pd.DataFrame(threshold_results)

best_threshold_row = threshold_df.loc[
    threshold_df["F1"].idxmax()
]

selected_threshold = float(
    best_threshold_row["Threshold"]
)

print("\n========== THRESHOLD COMPARISON ==========")
print(threshold_df.round(4).to_string(index=False))
print("\nSelected threshold:", selected_threshold)

threshold_df.to_csv(
    REPORT_DIR / "cancellation_threshold_comparison.csv",
    index=False
)


# =========================================================
# STEP 12: VALIDATION BUSINESS COST ANALYSIS
# =========================================================

business_predictions = (
    selected_val_probabilities >= selected_threshold
).astype(int)

tn, fp, fn, tp = confusion_matrix(
    y_val,
    business_predictions,
    labels=[0, 1]
).ravel()

validation_business_cost = (
    fn * FALSE_NEGATIVE_COST_INR
    + fp * FALSE_POSITIVE_COST_INR
)

print("\n========== VALIDATION BUSINESS COST ==========")
print("Assumed false-negative cost:", FALSE_NEGATIVE_COST_INR)
print("Assumed false-positive cost:", FALSE_POSITIVE_COST_INR)
print("False negatives:", fn)
print("False positives:", fp)
print("Estimated validation cost:", validation_business_cost)

cost_results = []

for threshold in np.arange(0.10, 0.81, 0.05):

    predictions = (
        selected_val_probabilities >= threshold
    ).astype(int)

    tn_i, fp_i, fn_i, tp_i = confusion_matrix(
        y_val,
        predictions,
        labels=[0, 1]
    ).ravel()

    total_cost = (
        fn_i * FALSE_NEGATIVE_COST_INR
        + fp_i * FALSE_POSITIVE_COST_INR
    )

    cost_results.append({
        "Threshold": round(float(threshold), 2),
        "False Negatives": fn_i,
        "False Positives": fp_i,
        "Estimated Cost INR": total_cost
    })

cost_df = pd.DataFrame(cost_results)

cost_df.to_csv(
    REPORT_DIR / "cancellation_business_cost.csv",
    index=False
)

print("\nBusiness cost comparison:")
print(cost_df.to_string(index=False))


# =========================================================
# STEP 13: FINAL TRAINING ON TRAIN + VALIDATION
# =========================================================

X_train_full = pd.concat(
    [X_train, X_val],
    axis=0
)

y_train_full = pd.concat(
    [y_train, y_val],
    axis=0
)

final_preprocessor = create_preprocessor()

X_train_full_processed = final_preprocessor.fit_transform(
    X_train_full
)

X_test_processed = final_preprocessor.transform(X_test)

final_model = candidate_models.get(best_model_name)

if final_model is None:
    final_model = create_xgboost()

if best_model_name.startswith("SMOTE"):
    final_sampler = SMOTE(random_state=RANDOM_STATE)

    X_final, y_final = final_sampler.fit_resample(
        X_train_full_processed,
        y_train_full
    )

elif best_model_name.startswith("ADASYN"):
    final_sampler = ADASYN(random_state=RANDOM_STATE)

    X_final, y_final = final_sampler.fit_resample(
        X_train_full_processed,
        y_train_full
    )

else:
    X_final = X_train_full_processed
    y_final = y_train_full

final_model.fit(X_final, y_final)


# =========================================================
# STEP 14: FINAL TEST EVALUATION — ONCE
# =========================================================

test_probabilities = final_model.predict_proba(
    X_test_processed
)[:, 1]

test_predictions = (
    test_probabilities >= selected_threshold
).astype(int)

print("\n========== FINAL TEST RESULTS ==========")
print("Selected model:", best_model_name)
print("Selected threshold:", selected_threshold)

print("Accuracy:", round(
    accuracy_score(y_test, test_predictions), 4
))

print("Average Precision:", round(
    average_precision_score(y_test, test_probabilities), 4
))

print("ROC-AUC:", round(
    roc_auc_score(y_test, test_probabilities), 4
))

print("Precision:", round(
    precision_score(y_test, test_predictions, zero_division=0), 4
))

print("Recall:", round(
    recall_score(y_test, test_predictions, zero_division=0), 4
))

print("F1:", round(
    f1_score(y_test, test_predictions, zero_division=0), 4
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, test_predictions))

print("\nClassification Report:")
print(classification_report(
    y_test,
    test_predictions,
    zero_division=0
))

test_tn, test_fp, test_fn, test_tp = confusion_matrix(
    y_test,
    test_predictions,
    labels=[0, 1]
).ravel()

test_business_cost = (
    test_fn * FALSE_NEGATIVE_COST_INR
    + test_fp * FALSE_POSITIVE_COST_INR
)

print("\nTest estimated business cost:", test_business_cost)


# =========================================================
# STEP 15: SHAP EXPLAINABILITY
# =========================================================

print("\n========== SHAP EXPLAINABILITY ==========")

# Separate XGBoost model for feature explanation.
# Fit only on training + validation data.
shap_model = create_xgboost()

shap_model.fit(
    X_train_full_processed,
    y_train_full
)

feature_names = final_preprocessor.get_feature_names_out()

sample_size = min(
    500,
    X_train_full_processed.shape[0]
)

rng = np.random.default_rng(RANDOM_STATE)

sample_indices = rng.choice(
    X_train_full_processed.shape[0],
    size=sample_size,
    replace=False
)

X_shap = X_train_full_processed[sample_indices]

explainer = shap.TreeExplainer(shap_model)
shap_values = explainer.shap_values(X_shap)

mean_abs_shap = np.abs(shap_values).mean(axis=0)

shap_importance = pd.DataFrame({
    "Feature": feature_names,
    "Mean Absolute SHAP": mean_abs_shap
}).sort_values(
    "Mean Absolute SHAP",
    ascending=False
)

print("\nTop SHAP features:")
print(shap_importance.head(15).to_string(index=False))

shap_importance.to_csv(
    REPORT_DIR / "cancellation_shap_importance.csv",
    index=False
)

plt.figure(figsize=(10, 7))

shap.summary_plot(
    shap_values,
    X_shap,
    feature_names=feature_names,
    show=False,
    max_display=15
)

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "cancellation_shap_summary.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close()


# =========================================================
# STEP 16: XGBOOST FEATURE IMPORTANCE
# =========================================================

feature_importance = pd.DataFrame({
    "Feature": feature_names,
    "Importance": shap_model.feature_importances_
}).sort_values(
    "Importance",
    ascending=False
)

feature_importance.to_csv(
    REPORT_DIR / "cancellation_xgboost_feature_importance.csv",
    index=False
)


# =========================================================
# STEP 17: SAVE API-COMPATIBLE MODEL
# =========================================================

cancellation_pipeline = Pipeline([
    ("preprocessor", final_preprocessor),
    ("model", final_model)
])

model_path = MODEL_DIR / "cancellation_model.joblib"

joblib.dump(
    {
        "pipeline": cancellation_pipeline,
        "threshold": selected_threshold,
        "feature_columns": feature_columns
    },
    model_path
)

print("\n========== CANCELLATION MODEL SAVED ==========")
print("Model path:", model_path)
print("Selected model:", best_model_name)
print("Threshold:", selected_threshold)

print("\nGenerated reports:")
for path in sorted(REPORT_DIR.glob("cancellation_*")):
    print(path.name)

print("\n========== CANCELLATION TRAINING COMPLETED ==========")
