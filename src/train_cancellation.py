from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.ensemble import RandomForestClassifier

import pandas as pd
from pathlib import Path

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
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\n========== TRAIN TEST SPLIT ==========")

print("Training Features:", X_train.shape)
print("Testing Features:", X_test.shape)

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
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numerical_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ]
)

# Fit only on training data
X_train_processed = preprocessor.fit_transform(X_train)

# Transform testing data
X_test_processed = preprocessor.transform(X_test)

print("\n========== PREPROCESSING RESULTS ==========")

print("Training Data Shape:", X_train_processed.shape)
print("Testing Data Shape:", X_test_processed.shape)

print("\nPreprocessing Completed Successfully!")

# Create baseline model
baseline_model = DummyClassifier(strategy="most_frequent")

# Train baseline model
baseline_model.fit(X_train_processed, y_train)

# Generate predictions
baseline_predictions = baseline_model.predict(X_test_processed)

# Evaluate baseline model
print("\n========== BASELINE MODEL RESULTS ==========")

print(
    "Accuracy:",
    round(accuracy_score(y_test, baseline_predictions), 4)
)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, baseline_predictions))

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        baseline_predictions,
        zero_division=0
    )
)

print("\n========== BASELINE EVALUATION COMPLETED ==========")

# Create Logistic Regression model
logistic_model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=42
)

# Train the model
logistic_model.fit(X_train_processed, y_train)

# Generate predictions
logistic_predictions = logistic_model.predict(X_test_processed)

# Evaluate model
print("\n========== LOGISTIC REGRESSION RESULTS ==========")

print(
    "Accuracy:",
    round(accuracy_score(y_test, logistic_predictions), 4)
)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, logistic_predictions))

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        logistic_predictions,
        zero_division=0
    )
)

print("\n========== LOGISTIC REGRESSION COMPLETED ==========")
# Get cancellation probabilities
logistic_probabilities = logistic_model.predict_proba(
    X_test_processed
)[:, 1]

# Calculate ranking metrics
average_precision = average_precision_score(
    y_test,
    logistic_probabilities
)

roc_auc = roc_auc_score(
    y_test,
    logistic_probabilities
)

print("\n========== PROBABILITY-BASED EVALUATION ==========")

print("Average Precision (AP):", round(average_precision, 4))
print("ROC-AUC:", round(roc_auc, 4))

print("\n========== EVALUATION COMPLETED ==========")

# Create Random Forest model
random_forest_model = RandomForestClassifier(
    n_estimators=300,
    max_features="sqrt",
    min_samples_leaf=3,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

# Train the model
random_forest_model.fit(X_train_processed, y_train)

# Generate predictions
rf_predictions = random_forest_model.predict(X_test_processed)

# Generate cancellation probabilities
rf_probabilities = random_forest_model.predict_proba(
    X_test_processed
)[:, 1]

# Evaluate model
print("\n========== RANDOM FOREST RESULTS ==========")

print(
    "Accuracy:",
    round(accuracy_score(y_test, rf_predictions), 4)
)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, rf_predictions))

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        rf_predictions,
        zero_division=0
    )
)

print(
    "\nAverage Precision:",
    round(average_precision_score(y_test, rf_probabilities), 4)
)

print(
    "ROC-AUC:",
    round(roc_auc_score(y_test, rf_probabilities), 4)
)

print("\n========== RANDOM FOREST COMPLETED ==========")
# ==========================================
# MODEL COMPARISON
# ==========================================

comparison = pd.DataFrame({
    "Model": ["Logistic Regression", "Random Forest"],
    "Accuracy": [
        accuracy_score(y_test, logistic_predictions),
        accuracy_score(y_test, rf_predictions)
    ],
    "Average Precision": [
        average_precision_score(y_test, logistic_probabilities),
        average_precision_score(y_test, rf_probabilities)
    ],
    "ROC-AUC": [
        roc_auc_score(y_test, logistic_probabilities),
        roc_auc_score(y_test, rf_probabilities)
    ]
})

print("\n========== MODEL COMPARISON ==========")
print(comparison.round(4).to_string(index=False))
