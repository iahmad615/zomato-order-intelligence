from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score, recall_score, f1_score
from sklearn.impute import SimpleImputer
import pandas as pd
from pathlib import Path

import joblib
from sklearn.pipeline import Pipeline
# Project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Clean dataset path
DATA_PATH = BASE_DIR / "data" / "processed" / "clean_orders.csv"

# Load cleaned dataset
df = pd.read_csv(DATA_PATH)

print("========== CANCELLATION MODEL ==========")

print("\nDataset Shape:")
print(df.shape)

print("\nFirst 5 Records:")
print(df.head())

print("\nTarget Distribution:")
print(df["cancelled"].value_counts())

print("\n========== DATA LOADED SUCCESSFULLY ==========")

# Select features for cancellation prediction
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

# Input features
X = df[feature_columns]

# Target variable
y = df["cancelled"]

print("\n========== FEATURES AND TARGET ==========")

print("\nFeature Shape:")
print(X.shape)

print("\nTarget Shape:")
print(y.shape)

print("\nSelected Features:")
print(X.columns.tolist())

print("\nTarget Classes:")
print(y.value_counts())

print("\n========== FEATURE SELECTION COMPLETED ==========")

from sklearn.model_selection import train_test_split

# Split dataset into training and testing sets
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
print("\n========== TRAIN TEST SPLIT ==========")

print("Training Features:", X_train.shape)
print("Validation Features:", X_val.shape)
print("Testing Features:", X_test.shape)

print("\nValidation Target Distribution:")
print(y_val.value_counts())
print("\nTraining Target Distribution:")
print(y_train.value_counts())

print("\nTesting Target Distribution:")
print(y_test.value_counts())

print("\n========== SPLIT COMPLETED ==========")

# Separate numerical and categorical features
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

# Create preprocessing transformer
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

# Fit only on training data
X_train_processed = preprocessor.fit_transform(X_train)
X_val_processed = preprocessor.transform(X_val)
# Transform testing data
X_test_processed = preprocessor.transform(X_test)

print("\n========== PREPROCESSING RESULTS ==========")

print("Training Data Shape:", X_train_processed.shape)
print("Testing Data Shape:", X_test_processed.shape)

print("\nPreprocessing Completed Successfully!")

# Create baseline model

# ==========================================
# MODEL TRAINING AND VALIDATION COMPARISON
# ==========================================

# Baseline model (for final reference only)
baseline_model = DummyClassifier(strategy="most_frequent")
baseline_model.fit(X_train_processed, y_train)

# Candidate models
candidate_models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        max_features="sqrt",
        min_samples_leaf=3,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
}

validation_results = []
trained_models = {}
validation_probabilities = {}

# Train and compare using VALIDATION data only
for model_name, model in candidate_models.items():

    model.fit(X_train_processed, y_train)

    val_probabilities = model.predict_proba(
        X_val_processed
    )[:, 1]

    trained_models[model_name] = model
    validation_probabilities[model_name] = val_probabilities

    validation_results.append({
        "Model": model_name,
        "Average Precision": average_precision_score(
            y_val, val_probabilities
        ),
        "ROC-AUC": roc_auc_score(
            y_val, val_probabilities
        )
    })

validation_comparison = pd.DataFrame(validation_results)

print("\n========== VALIDATION MODEL COMPARISON ==========")
print(validation_comparison.round(4).to_string(index=False))

# Select model using validation Average Precision
best_model_name = validation_comparison.loc[
    validation_comparison["Average Precision"].idxmax(),
    "Model"
]

selected_model = trained_models[best_model_name]
selected_val_probabilities = validation_probabilities[
    best_model_name
]

print("\nSelected Model:", best_model_name)

# ==========================================
# THRESHOLD TUNING - VALIDATION DATA ONLY
# ==========================================

threshold_results = []

for threshold in [
    0.10, 0.15, 0.20, 0.25, 0.30,
    0.35, 0.40, 0.45, 0.50, 0.55,
    0.60, 0.65, 0.70, 0.75, 0.80
]:

    val_predictions = (
        selected_val_probabilities >= threshold
    ).astype(int)

    threshold_results.append({
        "Threshold": threshold,
        "Precision": precision_score(
            y_val, val_predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_val, val_predictions, zero_division=0
        ),
        "F1-Score": f1_score(
            y_val, val_predictions, zero_division=0
        )
    })

threshold_df = pd.DataFrame(threshold_results)

print("\n========== VALIDATION THRESHOLD RESULTS ==========")
print(threshold_df.round(4).to_string(index=False))

best_threshold_row = threshold_df.loc[
    threshold_df["F1-Score"].idxmax()
]

selected_threshold = float(best_threshold_row["Threshold"])

print("\nSelected Threshold:", selected_threshold)

# ==========================================
# FINAL TEST EVALUATION - ONCE ONLY
# ==========================================

test_probabilities = selected_model.predict_proba(
    X_test_processed
)[:, 1]

test_predictions = (
    test_probabilities >= selected_threshold
).astype(int)

print("\n========== FINAL TEST EVALUATION ==========")

print("Selected Model:", best_model_name)
print("Selected Threshold:", selected_threshold)

print(
    "Accuracy:",
    round(accuracy_score(y_test, test_predictions), 4)
)

print(
    "Average Precision:",
    round(average_precision_score(y_test, test_probabilities), 4)
)

print(
    "ROC-AUC:",
    round(roc_auc_score(y_test, test_probabilities), 4)
)

print(
    "Precision:",
    round(precision_score(y_test, test_predictions, zero_division=0), 4)
)

print(
    "Recall:",
    round(recall_score(y_test, test_predictions, zero_division=0), 4)
)

print(
    "F1-Score:",
    round(f1_score(y_test, test_predictions, zero_division=0), 4)
)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, test_predictions))

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        test_predictions,
        zero_division=0
    )
)

# Baseline evaluation for reference
baseline_predictions = baseline_model.predict(X_test_processed)

print("\n========== BASELINE TEST RESULTS ==========")
print(
    "Baseline Accuracy:",
    round(accuracy_score(y_test, baseline_predictions), 4)
)
print(
    "Baseline Average Precision:",
    round(
        average_precision_score(
            y_test,
            baseline_model.predict_proba(X_test_processed)[:, 1]
        ),
        4
    )
)

# ==========================================
# SAVE SELECTED CANCELLATION MODEL
# ==========================================

cancellation_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", selected_model)
])

model_path = BASE_DIR / "models" / "cancellation_model.joblib"

joblib.dump(
    {
        "pipeline": cancellation_pipeline,
        "threshold": selected_threshold,
        "feature_columns": feature_columns
    },
    model_path
)

print("\n========== MODEL SAVED ==========")
print("Model Path:", model_path)
print("Selected Model:", best_model_name)
print("Selected Threshold:", selected_threshold)
