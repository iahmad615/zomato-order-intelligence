
from pathlib import Path
import sys
import hashlib
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from src.features import build_features


DATA_DIR = ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
MODEL_DIR = ROOT / "models"
DOCS_DIR = ROOT / "docs" / "partB"
REPORT_DIR = ROOT / "reports"
EXPERIMENT_DIR = ROOT / "experiments"


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def markdown_table(df):
    if df.empty:
        return "_No records available._"

    columns = list(df.columns)
    rows = [columns] + df.astype(str).values.tolist()
    widths = [
        max(len(str(row[i])) for row in rows)
        for i in range(len(columns))
    ]

    header = "| " + " | ".join(
        str(v).ljust(widths[i]) for i, v in enumerate(rows[0])
    ) + " |"

    separator = "| " + " | ".join(
        "-" * widths[i] for i in range(len(columns))
    ) + " |"

    body = [
        "| " + " | ".join(
            str(v).ljust(widths[i]) for i, v in enumerate(row)
        ) + " |"
        for row in rows[1:]
    ]

    return "\n".join([header, separator] + body)


def main():
    for folder in (DOCS_DIR, REPORT_DIR, EXPERIMENT_DIR):
        folder.mkdir(parents=True, exist_ok=True)

    test_path = PROCESSED_DIR / "test_orders_imputed.csv"
    restaurant_path = DATA_DIR / "restaurants.csv"

    test_df = pd.read_csv(test_path)
    restaurants = pd.read_csv(restaurant_path)

    required = [
        "order_id", "restaurant_id", "city", "distance_km",
        "order_hour", "cancelled", "delivery_time_min",
        "weather", "time_of_day", "items", "order_day",
        "is_weekend", "order_month",
    ]

    missing = set(required) - set(test_df.columns)
    if missing:
        raise ValueError(f"Missing test columns: {sorted(missing)}")

    restaurant_lookup = restaurants[
        ["restaurant_id", "avg_prep_min"]
    ].drop_duplicates("restaurant_id")

    test_df = test_df.merge(
        restaurant_lookup,
        on="restaurant_id",
        how="left",
        validate="many_to_one",
    )

    test_df["is_peak_hour"] = (
        test_df["order_hour"].between(19, 21).astype(int)
    )

    test_df = test_df[
        (test_df["cancelled"] == 0)
        & test_df["delivery_time_min"].notna()
    ].copy()

    test_df["delivery_time_min"] = pd.to_numeric(
        test_df["delivery_time_min"], errors="coerce"
    )
    test_df = test_df.dropna(
        subset=["delivery_time_min", "avg_prep_min"]
    )

    if test_df.empty:
        raise ValueError("No valid completed test orders found.")

    dataset_hash = sha256_file(test_path)

    model_files = [
        ("Scenario A", MODEL_DIR / "eta_order_placement.joblib"),
        ("Scenario B", MODEL_DIR / "eta_updated.joblib"),
    ]

    records = []
    city_frames = []
    distance_frames = []

    for scenario, model_path in model_files:
        if not model_path.exists():
            raise FileNotFoundError(model_path)

        pipeline = joblib.load(model_path)

        freq_counts = (
            pipeline.named_steps["feature_builder"]
            .kw_args["freq_counts"]
        )

        # Use the same feature-generation function as the saved pipeline.
        prepared = build_features(test_df, freq_counts)

        feature_columns = list(
            pipeline.named_steps["preprocessor"].feature_names_in_
        )

        missing_features = set(feature_columns) - set(prepared.columns)
        if missing_features:
            raise ValueError(
                f"{scenario} missing features: {sorted(missing_features)}"
            )

        X_test = prepared[feature_columns].copy()
        y_test = prepared["delivery_time_min"].to_numpy()

        predictions = pipeline.predict(X_test)
        residuals = y_test - predictions

        evaluation = pd.DataFrame({
            "order_id": prepared["order_id"].values,
            "city": prepared["city"].values,
            "distance_km": prepared["distance_km"].values,
            "actual_minutes": y_test,
            "predicted_minutes": predictions,
            "residual_minutes": residuals,
            "absolute_error": np.abs(residuals),
        })

        mae = mean_absolute_error(y_test, predictions)
        rmse = np.sqrt(mean_squared_error(y_test, predictions))
        r2 = r2_score(y_test, predictions)

        city_summary = (
            evaluation.groupby("city")
            .agg(
                test_orders=("order_id", "count"),
                MAE=("absolute_error", "mean"),
                mean_residual=("residual_minutes", "mean"),
            )
            .reset_index()
        )
        city_summary.insert(0, "scenario", scenario)
        city_frames.append(city_summary)

        evaluation["distance_band"] = pd.cut(
            evaluation["distance_km"],
            bins=[-np.inf, 2, 5, 10, np.inf],
            labels=["0-2 km", "2-5 km", "5-10 km", "10+ km"],
        )

        distance_summary = (
            evaluation.groupby("distance_band", observed=False)
            .agg(
                test_orders=("order_id", "count"),
                MAE=("absolute_error", "mean"),
                mean_residual=("residual_minutes", "mean"),
            )
            .reset_index()
        )
        distance_summary.insert(0, "scenario", scenario)
        distance_frames.append(distance_summary)

        model_size = model_path.stat().st_size

        records.append({
            "scenario": scenario,
            "model_file": model_path.name,
            "model_sha256": sha256_file(model_path),
            "model_size_bytes": model_size,
            "model_size_mb": round(model_size / (1024 * 1024), 4),
            "test_dataset_sha256": dataset_hash,
            "test_rows": len(y_test),
            "MAE": round(mae, 6),
            "RMSE": round(rmse, 6),
            "R2": round(r2, 6),
        })

        print(f"\n{scenario}")
        print(f"Test rows: {len(y_test)}")
        print(f"MAE: {mae:.4f}")
        print(f"RMSE: {rmse:.4f}")
        print(f"R2: {r2:.4f}")

    artifact_report = pd.DataFrame(records)
    city_report = pd.concat(city_frames, ignore_index=True)
    distance_report = pd.concat(distance_frames, ignore_index=True)

    city_report.to_csv(
        DOCS_DIR / "eta_residuals_by_city.csv", index=False
    )
    distance_report.to_csv(
        DOCS_DIR / "eta_residuals_by_distance.csv", index=False
    )
    artifact_report.to_csv(
        DOCS_DIR / "eta_artifact_hash_report.csv", index=False
    )

    experiment_path = EXPERIMENT_DIR / "experiment_log.csv"

    new_rows = pd.DataFrame([
        {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            **record,
        }
        for record in records
    ])

    if experiment_path.exists():
        old_rows = pd.read_csv(experiment_path)
        combined = pd.concat(
            [old_rows, new_rows], ignore_index=True, sort=False
        )
    else:
        combined = new_rows

    combined = combined.drop_duplicates(
        subset=[
            "scenario",
            "model_sha256",
            "test_dataset_sha256",
        ],
        keep="last",
    )
    combined.to_csv(experiment_path, index=False)

    report = [
        "# ETA Artifact and Residual Audit",
        "",
        f"Audit timestamp UTC: {datetime.now(timezone.utc).isoformat()}",
        "",
        "## Evaluation summary",
        "",
        markdown_table(artifact_report),
        "",
        "## City-wise residual analysis",
        "",
        markdown_table(city_report.round(4)),
        "",
        "## Distance-wise residual analysis",
        "",
        markdown_table(distance_report.round(4)),
        "",
        "## Reproducibility",
        "",
        f"- Test dataset SHA-256: `{dataset_hash}`",
        "- Model SHA-256 and file sizes are recorded in "
        "`docs/partB/eta_artifact_hash_report.csv`.",
        "- Experiment history: `experiments/experiment_log.csv`.",
        "- Existing models were evaluated without retraining or overwriting.",
        "",
    ]

    report_path = REPORT_DIR / "partB_eta_artifact_audit.md"
    report_path.write_text("\n".join(report), encoding="utf-8")

    print("\n========== ETA AUDIT COMPLETE ==========")
    print(f"City residuals: {DOCS_DIR / 'eta_residuals_by_city.csv'}")
    print(f"Distance residuals: {DOCS_DIR / 'eta_residuals_by_distance.csv'}")
    print(f"Artifact report: {DOCS_DIR / 'eta_artifact_hash_report.csv'}")
    print(f"Experiment log: {experiment_path}")
    print(f"Markdown report: {report_path}")


if __name__ == "__main__":
    main()
