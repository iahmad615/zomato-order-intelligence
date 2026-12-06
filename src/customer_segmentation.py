
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


# ==========================================
# 1. PROJECT PATHS AND CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "customers.csv"
OUTPUT_DIR = BASE_DIR / "data" / "processed"
DOCS_DIR = BASE_DIR / "docs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
DOCS_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
K_VALUES = range(2, 9)

FEATURE_COLUMNS = [
    "monthly_orders",
    "avg_order_value_inr",
    "promo_share",
    "late_night_share",
]


# ==========================================
# 2. LOAD AND VALIDATE CUSTOMER DATA
# ==========================================

customers = pd.read_csv(DATA_PATH)

print("\n========== CUSTOMER SEGMENTATION ==========")
print("Dataset shape:", customers.shape)

required_columns = ["customer_id", "city"] + FEATURE_COLUMNS

missing_columns = [
    column for column in required_columns
    if column not in customers.columns
]

if missing_columns:
    raise ValueError(f"Missing required columns: {missing_columns}")

if customers["customer_id"].duplicated().any():
    raise ValueError("Duplicate customer IDs detected.")

if customers[required_columns].isnull().any().any():
    raise ValueError("Missing values found in required columns.")

if not customers[FEATURE_COLUMNS].apply(
    lambda column: pd.api.types.is_numeric_dtype(column)
).all():
    raise ValueError("All clustering features must be numeric.")

if len(customers) <= max(K_VALUES):
    raise ValueError("Not enough customers for the requested K values.")

print("Customer data validation passed.")
print("Customers available:", len(customers))
print("Features:", FEATURE_COLUMNS)


# ==========================================
# 3. PREPARE AND SCALE FEATURES
# ==========================================

X = customers[FEATURE_COLUMNS].copy()

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("\nFeature scaling completed.")
print("Scaled feature shape:", X_scaled.shape)


# ==========================================
# 4. EVALUATE DIFFERENT K VALUES
# ==========================================

evaluation_results = []

print("\n========== CLUSTER EVALUATION ==========")

for k in K_VALUES:

    kmeans = KMeans(
        n_clusters=k,
        random_state=RANDOM_STATE,
        n_init=20
    )

    labels = kmeans.fit_predict(X_scaled)

    inertia = kmeans.inertia_
    silhouette = silhouette_score(X_scaled, labels)

    evaluation_results.append({
        "k": k,
        "inertia": inertia,
        "silhouette_score": silhouette
    })

    print(
        f"K={k} | "
        f"Inertia={inertia:.2f} | "
        f"Silhouette={silhouette:.4f}"
    )


# ==========================================
# 5. SAVE EVALUATION RESULTS
# ==========================================

evaluation_df = pd.DataFrame(evaluation_results)

evaluation_path = OUTPUT_DIR / "segmentation_evaluation.csv"
evaluation_df.to_csv(evaluation_path, index=False)

print("\nEvaluation results saved:", evaluation_path)


# ==========================================
# 6. ELBOW METHOD PLOT
# ==========================================

plt.figure(figsize=(9, 5))

plt.plot(
    evaluation_df["k"],
    evaluation_df["inertia"],
    marker="o"
)

plt.title("Customer Segmentation - Elbow Method")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia")
plt.xticks(list(K_VALUES))
plt.grid(True, alpha=0.3)
plt.tight_layout()

elbow_path = DOCS_DIR / "customer_segmentation_elbow.png"
plt.savefig(elbow_path, dpi=150)
plt.close()

print("Elbow plot saved:", elbow_path)


# ==========================================
# 7. SILHOUETTE SCORE PLOT
# ==========================================

plt.figure(figsize=(9, 5))

plt.plot(
    evaluation_df["k"],
    evaluation_df["silhouette_score"],
    marker="o"
)

plt.title("Customer Segmentation - Silhouette Scores")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Silhouette Score")
plt.xticks(list(K_VALUES))
plt.grid(True, alpha=0.3)
plt.tight_layout()

silhouette_path = DOCS_DIR / "customer_segmentation_silhouette.png"
plt.savefig(silhouette_path, dpi=150)
plt.close()

print("Silhouette plot saved:", silhouette_path)


# ==========================================
# 8. DISPLAY EVALUATION SUMMARY
# ==========================================

print("\n========== FINAL EVALUATION SUMMARY ==========")

print(
    evaluation_df.to_string(
        index=False,
        formatters={
            "inertia": "{:.2f}".format,
            "silhouette_score": "{:.4f}".format
        }
    )
)

print("\nEvaluation stage completed.")
print("Final cluster count will be selected after reviewing the results.")

# ==========================================
# 9. FINAL K-MEANS MODEL
# ==========================================

FINAL_K = 3

final_kmeans = KMeans(
    n_clusters=FINAL_K,
    random_state=RANDOM_STATE,
    n_init=20
)

final_labels = final_kmeans.fit_predict(X_scaled)

segmented_customers = customers.copy()
segmented_customers["cluster"] = final_labels

print("\n========== FINAL CLUSTER ASSIGNMENTS ==========")
print("Selected K:", FINAL_K)
print("Customers assigned:", len(segmented_customers))


# ==========================================
# 10. CLUSTER SIZE DISTRIBUTION
# ==========================================

cluster_sizes = (
    segmented_customers["cluster"]
    .value_counts()
    .sort_index()
)

cluster_distribution = pd.DataFrame({
    "cluster": cluster_sizes.index,
    "customer_count": cluster_sizes.values,
    "percentage": (
        cluster_sizes.values / len(segmented_customers) * 100
    ).round(2)
})

print("\n========== CLUSTER DISTRIBUTION ==========")
print(cluster_distribution.to_string(index=False))


# ==========================================
# 11. CUSTOMER SEGMENT PROFILES
# ==========================================

segment_profile = (
    segmented_customers
    .groupby("cluster")
    .agg(
        customer_count=("customer_id", "count"),
        monthly_orders=("monthly_orders", "mean"),
        avg_order_value_inr=("avg_order_value_inr", "mean"),
        promo_share=("promo_share", "mean"),
        late_night_share=("late_night_share", "mean")
    )
    .round(2)
)

segment_profile["percentage"] = (
    segment_profile["customer_count"]
    / len(segmented_customers) * 100
).round(2)

print("\n========== CUSTOMER SEGMENT PROFILES ==========")
print(segment_profile.to_string())


# ==========================================
# 12. CITY DISTRIBUTION BY CLUSTER
# ==========================================

city_distribution = pd.crosstab(
    segmented_customers["cluster"],
    segmented_customers["city"],
    normalize="index"
).mul(100).round(2)

print("\n========== CITY DISTRIBUTION BY CLUSTER (%) ==========")
print(city_distribution.to_string())


# ==========================================
# 13. SAVE SEGMENTATION OUTPUTS
# ==========================================

segmented_path = OUTPUT_DIR / "customer_segments.csv"
profile_path = OUTPUT_DIR / "customer_segment_profiles.csv"
city_path = OUTPUT_DIR / "customer_segment_city_distribution.csv"

segmented_customers.to_csv(segmented_path, index=False)
segment_profile.to_csv(profile_path)
city_distribution.to_csv(city_path)

print("\n========== OUTPUT FILES SAVED ==========")
print("Customer assignments:", segmented_path)
print("Segment profiles:", profile_path)
print("City distribution:", city_path)

print("\nCustomer segmentation completed successfully.")

# ==========================================
# 14. SAVE TRAINED SEGMENTATION MODEL
# ==========================================

MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

model_artifact = {
    "scaler": scaler,
    "kmeans": final_kmeans,
    "feature_columns": FEATURE_COLUMNS,
    "n_clusters": FINAL_K,
    "random_state": RANDOM_STATE
}

model_path = MODEL_DIR / "customer_segmentation.joblib"

joblib.dump(model_artifact, model_path)

print("\nSegmentation model saved:", model_path)
print("Model artifact saved successfully.")
