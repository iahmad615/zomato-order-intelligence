from pathlib import Path
import copy
import random
import warnings

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

warnings.filterwarnings("ignore")

# ============================================================
# CONFIGURATION
# ============================================================

SEED = 42
BATCH_SIZE = 256
MAX_EPOCHS = 60
PATIENCE = 8
LEARNING_RATE = 0.001

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "processed" / "clean_orders.csv"
SPLIT_PATH = ROOT / "docs" / "partB" / "cancellation_split_ids.csv"

MODEL_PATH = ROOT / "models" / "neural_cancellation.pt"
PREPROCESSOR_PATH = ROOT / "models" / "neural_cancellation_preprocessor.joblib"

REPORT_DIR = ROOT / "docs" / "partB"
REPORT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

NUMERIC_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "promo_used",
    "order_hour",
    "order_day",
    "is_weekend",
    "order_month",
]

CATEGORICAL_FEATURES = [
    "city",
    "weather",
    "payment_mode",
    "time_of_day",
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "cancelled"
ID_COLUMN = "order_id"


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# MODEL ARCHITECTURE
# ============================================================

class CancellationMLP(nn.Module):

    def __init__(self, input_dim):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),

            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),

            nn.Linear(32, 1),
        )

        self.apply(self.initialize_weights)

    @staticmethod
    def initialize_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.kaiming_normal_(
                module.weight,
                nonlinearity="relu"
            )
            nn.init.zeros_(module.bias)

    def forward(self, x):
        return self.network(x).squeeze(1)


# ============================================================
# DATA LOADING AND SPLIT AUDIT
# ============================================================

def load_data():

    print("\n========== DATA AND SPLIT AUDIT ==========")

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    if not SPLIT_PATH.exists():
        raise FileNotFoundError(
            f"Shared split file not found: {SPLIT_PATH}"
        )

    data = pd.read_csv(DATA_PATH)
    split_data = pd.read_csv(SPLIT_PATH)

    required_split_columns = {ID_COLUMN, "split"}

    if not required_split_columns.issubset(split_data.columns):
        raise ValueError(
            "Split file must contain order_id and split columns."
        )

    required_columns = set(FEATURES + [TARGET, ID_COLUMN])

    missing = required_columns - set(data.columns)

    if missing:
        raise ValueError(
            f"Missing dataset columns: {sorted(missing)}"
        )

    data[ID_COLUMN] = data[ID_COLUMN].astype(str)
    split_data[ID_COLUMN] = split_data[ID_COLUMN].astype(str)

    if split_data[ID_COLUMN].duplicated().any():
        raise ValueError("Duplicate order IDs found in split file.")

    allowed_splits = {"train", "validation", "test"}

    if set(split_data["split"].unique()) != allowed_splits:
        raise ValueError(
            "Split file must contain train, validation and test."
        )

    data = data.drop_duplicates(subset=[ID_COLUMN])

    data_ids = set(data[ID_COLUMN])
    split_ids = set(split_data[ID_COLUMN])

    missing_ids = split_ids - data_ids

    if missing_ids:
        raise ValueError(
            f"{len(missing_ids)} split IDs are missing from clean data."
        )

    data = data[data[ID_COLUMN].isin(split_ids)].copy()

    merged = data.merge(
        split_data,
        on=ID_COLUMN,
        how="inner",
        validate="one_to_one"
    )

    train = merged[merged["split"] == "train"].copy()
    validation = merged[merged["split"] == "validation"].copy()
    test = merged[merged["split"] == "test"].copy()

    if min(len(train), len(validation), len(test)) == 0:
        raise ValueError("One or more data splits are empty.")

    train_ids = set(train[ID_COLUMN])
    validation_ids = set(validation[ID_COLUMN])
    test_ids = set(test[ID_COLUMN])

    assert train_ids.isdisjoint(validation_ids)
    assert train_ids.isdisjoint(test_ids)
    assert validation_ids.isdisjoint(test_ids)

    print("Clean dataset rows:", len(data))
    print("Training rows:", len(train))
    print("Validation rows:", len(validation))
    print("Testing rows:", len(test))
    print("Split ID overlap check: PASSED")

    print("\nCancellation rates:")
    print("Train:", round(train[TARGET].mean(), 4))
    print("Validation:", round(validation[TARGET].mean(), 4))
    print("Test:", round(test[TARGET].mean(), 4))

    return train, validation, test


# ============================================================
# PREPROCESSING
# ============================================================

def prepare_features(train, validation, test):

    print("\n========== PREPROCESSING ==========")

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer([
        ("num", numeric_pipeline, NUMERIC_FEATURES),
        ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
    ])

    X_train = preprocessor.fit_transform(train[FEATURES])
    X_validation = preprocessor.transform(validation[FEATURES])
    X_test = preprocessor.transform(test[FEATURES])

    X_train = np.asarray(X_train, dtype=np.float32)
    X_validation = np.asarray(X_validation, dtype=np.float32)
    X_test = np.asarray(X_test, dtype=np.float32)

    y_train = train[TARGET].astype(int).to_numpy()
    y_validation = validation[TARGET].astype(int).to_numpy()
    y_test = test[TARGET].astype(int).to_numpy()

    joblib.dump(preprocessor, PREPROCESSOR_PATH)

    print("Training features:", X_train.shape)
    print("Validation features:", X_validation.shape)
    print("Testing features:", X_test.shape)
    print("Preprocessor saved:", PREPROCESSOR_PATH)

    return (
        X_train,
        X_validation,
        X_test,
        y_train,
        y_validation,
        y_test,
        preprocessor,
    )


# ============================================================
# PYTORCH DATA HELPERS
# ============================================================

def make_loader(X, y, shuffle=False):

    dataset = torch.utils.data.TensorDataset(
        torch.tensor(X, dtype=torch.float32),
        torch.tensor(y, dtype=torch.float32),
    )

    return torch.utils.data.DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        drop_last=shuffle and len(dataset) > BATCH_SIZE,
    )


def predict_probabilities(model, X):

    model.eval()
    probabilities = []

    with torch.no_grad():

        for start in range(0, len(X), BATCH_SIZE):

            batch = torch.tensor(
                X[start:start + BATCH_SIZE],
                dtype=torch.float32,
                device=DEVICE,
            )

            logits = model(batch)
            probs = torch.sigmoid(logits)

            probabilities.extend(probs.cpu().numpy())

    return np.asarray(probabilities)


# ============================================================
# VALIDATION THRESHOLD
# ============================================================

def select_threshold(y_true, probabilities):

    thresholds = np.arange(0.10, 0.81, 0.05)

    rows = []

    for threshold in thresholds:

        predictions = (probabilities >= threshold).astype(int)

        rows.append({
            "threshold": round(float(threshold), 2),
            "precision": precision_score(
                y_true, predictions, zero_division=0
            ),
            "recall": recall_score(
                y_true, predictions, zero_division=0
            ),
            "f1": f1_score(
                y_true, predictions, zero_division=0
            ),
        })

    results = pd.DataFrame(rows)

    # Select threshold using validation F1 only.
    best_row = results.loc[results["f1"].idxmax()]

    results.to_csv(
        REPORT_DIR / "neural_threshold_comparison.csv",
        index=False
    )

    return float(best_row["threshold"]), results


# ============================================================
# CLASSICAL MODEL COMPARISON
# ============================================================

def evaluate_classical_model(X_test, y_test):

    print("\n========== CLASSICAL MODEL COMPARISON ==========")

    classical_path = ROOT / "models" / "cancellation_model.joblib"

    if not classical_path.exists():
        print("Classical cancellation model not found.")
        return None

    artifact = joblib.load(classical_path)

    pipeline = artifact["pipeline"]
    threshold = float(artifact["threshold"])

    probabilities = pipeline.predict_proba(
        X_test if False else _CLASSICAL_TEST_FEATURES
    )[:, 1]

    predictions = (probabilities >= threshold).astype(int)

    results = {
        "Model": "Classical Logistic Regression",
        "Threshold": threshold,
        "Accuracy": accuracy_score(y_test, predictions),
        "Average Precision": average_precision_score(
            y_test, probabilities
        ),
        "ROC-AUC": roc_auc_score(y_test, probabilities),
        "Precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "F1": f1_score(
            y_test, predictions, zero_division=0
        ),
    }

    return results


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(name, y_true, probabilities, threshold):

    predictions = (probabilities >= threshold).astype(int)

    return {
        "Model": name,
        "Threshold": threshold,
        "Accuracy": accuracy_score(y_true, predictions),
        "Average Precision": average_precision_score(
            y_true, probabilities
        ),
        "ROC-AUC": roc_auc_score(y_true, probabilities),
        "Precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "F1": f1_score(
            y_true, predictions, zero_division=0
        ),
    }


# ============================================================
# TRAINING
# ============================================================

def train_model(X_train, y_train, X_validation, y_validation):

    print("\n========== NEURAL NETWORK TRAINING ==========")

    model = CancellationMLP(
        input_dim=X_train.shape[1]
    ).to(DEVICE)

    class_counts = np.bincount(y_train, minlength=2)

    if class_counts[1] == 0:
        raise ValueError("Training data contains no cancellations.")

    positive_weight = class_counts[0] / class_counts[1]

    loss_function = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(
            [positive_weight],
            dtype=torch.float32,
            device=DEVICE,
        )
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    train_loader = make_loader(X_train, y_train, shuffle=True)

    best_ap = -1
    best_state = None
    best_epoch = 0
    patience_counter = 0

    history = []

    for epoch in range(1, MAX_EPOCHS + 1):

        model.train()
        epoch_losses = []

        for batch_X, batch_y in train_loader:

            batch_X = batch_X.to(DEVICE)
            batch_y = batch_y.to(DEVICE)

            optimizer.zero_grad()

            logits = model(batch_X)
            loss = loss_function(logits, batch_y)

            loss.backward()
            optimizer.step()

            epoch_losses.append(loss.item())

        validation_probabilities = predict_probabilities(
            model, X_validation
        )

        validation_ap = average_precision_score(
            y_validation,
            validation_probabilities
        )

        average_loss = float(np.mean(epoch_losses))

        history.append({
            "epoch": epoch,
            "training_loss": average_loss,
            "validation_average_precision": validation_ap,
        })

        print(
            f"Epoch {epoch:02d}/{MAX_EPOCHS} | "
            f"Loss: {average_loss:.4f} | "
            f"Validation AP: {validation_ap:.4f}"
        )

        if validation_ap > best_ap:

            best_ap = validation_ap
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            patience_counter = 0

        else:

            patience_counter += 1

        if patience_counter >= PATIENCE:

            print(f"Early stopping at epoch {epoch}.")
            break

    if best_state is None:
        raise RuntimeError("Training did not produce a valid checkpoint.")

    model.load_state_dict(best_state)

    pd.DataFrame(history).to_csv(
        REPORT_DIR / "neural_training_history.csv",
        index=False
    )

    print("\nBest epoch:", best_epoch)
    print("Best validation AP:", round(best_ap, 4))

    return model, best_epoch, best_ap


# ============================================================
# MAIN
# ============================================================

def main():

    global _CLASSICAL_TEST_FEATURES

    set_seed()

    print("=" * 65)
    print("PYTORCH CANCELLATION NEURAL CHALLENGER")
    print("=" * 65)

    print("PyTorch:", torch.__version__)
    print("Device:", DEVICE)

    train, validation, test = load_data()

    (
        X_train,
        X_validation,
        X_test,
        y_train,
        y_validation,
        y_test,
        preprocessor,
    ) = prepare_features(train, validation, test)

    model, best_epoch, best_validation_ap = train_model(
        X_train,
        y_train,
        X_validation,
        y_validation,
    )

    validation_probabilities = predict_probabilities(
        model, X_validation
    )

    neural_threshold, threshold_table = select_threshold(
        y_validation,
        validation_probabilities,
    )

    print("\nSelected neural threshold:", neural_threshold)

    # Evaluate neural model on the untouched test set.
    test_probabilities = predict_probabilities(model, X_test)

    neural_results = calculate_metrics(
        "PyTorch Neural Network",
        y_test,
        test_probabilities,
        neural_threshold,
    )

    print("\n========== NEURAL TEST RESULTS ==========")

    for metric, value in neural_results.items():
        print(f"{metric}: {value}")

    neural_predictions = (
        test_probabilities >= neural_threshold
    ).astype(int)

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, neural_predictions))

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        neural_predictions,
        zero_division=0,
    ))

    # Save checkpoint and preprocessing information.
    torch.save({
        "model_state_dict": model.state_dict(),
        "input_dim": X_train.shape[1],
        "threshold": neural_threshold,
        "best_epoch": best_epoch,
        "best_validation_ap": best_validation_ap,
        "features": FEATURES,
        "seed": SEED,
    }, MODEL_PATH)

    print("\nNeural model saved:", MODEL_PATH)

    # Compare classical and neural models on the same test IDs.
    _CLASSICAL_TEST_FEATURES = test[FEATURES].copy()

    classical_results = evaluate_classical_model(
        X_test,
        y_test,
    )

    comparison = [neural_results]

    if classical_results is not None:
        comparison.append(classical_results)

    comparison_df = pd.DataFrame(comparison)

    comparison_path = REPORT_DIR / "neural_vs_classical_comparison.csv"

    comparison_df.to_csv(
        comparison_path,
        index=False
    )

    print("\n========== SAME TEST SET MODEL COMPARISON ==========")
    print(comparison_df.to_string(index=False))

    # Save test IDs used by the neural challenger.
    test[[ID_COLUMN]].to_csv(
        REPORT_DIR / "neural_test_ids.csv",
        index=False
    )

    print("\nTest ID count:", len(test))
    print("Shared split file:", SPLIT_PATH)
    print("Comparison saved:", comparison_path)

    print("\n========== NEURAL CHALLENGER COMPLETED ==========")


if __name__ == "__main__":
    main()