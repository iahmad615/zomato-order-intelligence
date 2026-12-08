
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

INTERACTIONS_PATH = BASE_DIR / "data" / "interactions.csv"
RESTAURANTS_PATH = BASE_DIR / "data" / "restaurants.csv"

OUTPUT_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
TOP_N = 5
RELEVANT_RATING = 4


# ==========================================
# 2. LOAD AND VALIDATE DATA
# ==========================================

interactions = pd.read_csv(INTERACTIONS_PATH)
restaurants = pd.read_csv(RESTAURANTS_PATH)

print("\n========== RESTAURANT RECOMMENDATION ==========")

required_interaction_columns = [
    "user_id", "restaurant_id", "rating"
]

required_restaurant_columns = [
    "restaurant_id", "cuisine", "rating",
    "avg_prep_min", "price_tier"
]

if not set(required_interaction_columns).issubset(interactions.columns):
    raise ValueError("Required interaction columns are missing.")

if not set(required_restaurant_columns).issubset(restaurants.columns):
    raise ValueError("Required restaurant columns are missing.")

if interactions.isnull().any().any():
    raise ValueError("Missing values found in interactions.")

if restaurants[required_restaurant_columns].isnull().any().any():
    raise ValueError("Missing restaurant values found.")

if interactions.duplicated(
    subset=["user_id", "restaurant_id"]
).any():
    raise ValueError("Duplicate user-restaurant ratings found.")

if not interactions["rating"].between(1, 5).all():
    raise ValueError("Ratings must be between 1 and 5.")

if interactions["restaurant_id"].isin(
    restaurants["restaurant_id"]
).all() is False:
    raise ValueError("Unmatched restaurant IDs found.")

print("Data validation passed.")
print("Users:", interactions["user_id"].nunique())
print("Restaurants rated:", interactions["restaurant_id"].nunique())
print("Interactions:", len(interactions))


# ==========================================
# 3. PER-USER TRAIN-VALIDATION-TEST SPLIT
# ==========================================

train_parts = []
validation_parts = []
test_parts = []

for user_id, group in interactions.groupby("user_id"):

    group = group.sample(
        frac=1,
        random_state=RANDOM_STATE + int(user_id)
    )

    if len(group) < 2:
        train_parts.append(group)
        continue

    if len(group) == 2:
        test_parts.append(group.iloc[:1])
        train_parts.append(group.iloc[1:])
        continue

    test_count = max(1, round(len(group) * 0.15))
    validation_count = max(1, round(len(group) * 0.15))

    test_parts.append(group.iloc[:test_count])

    validation_parts.append(
        group.iloc[test_count:test_count + validation_count]
    )

    train_parts.append(
        group.iloc[test_count + validation_count:]
    )

train_data = pd.concat(train_parts, ignore_index=True)
validation_data = pd.concat(validation_parts, ignore_index=True)
test_data = pd.concat(test_parts, ignore_index=True)

print("\n========== TRAIN-VALIDATION-TEST SPLIT ==========")
print("Training interactions:", len(train_data))
print("Validation interactions:", len(validation_data))
print("Testing interactions:", len(test_data))
print("Validation users:", validation_data["user_id"].nunique())
print("Testing users:", test_data["user_id"].nunique())




# ==========================================
# 4. CREATE USER-ITEM MATRIX
# ==========================================

user_ids = sorted(interactions["user_id"].unique())
restaurant_ids = sorted(interactions["restaurant_id"].unique())

user_item_matrix = (
    train_data
    .pivot(
        index="user_id",
        columns="restaurant_id",
        values="rating"
    )
    .reindex(index=user_ids, columns=restaurant_ids)
)

user_means = user_item_matrix.mean(axis=1)

print("\nUser-item matrix shape:", user_item_matrix.shape)
print("Training matrix missing values:", int(user_item_matrix.isna().sum().sum()))


# ==========================================
# 5. ITEM-ITEM COSINE SIMILARITY
# ==========================================

centered_matrix = (
    user_item_matrix
    .sub(user_means, axis=0)
    .fillna(0)
)

similarity_values = cosine_similarity(
    centered_matrix.T
)

similarity_values = np.clip(similarity_values, 0, 1)

similarity_matrix = pd.DataFrame(
    similarity_values,
    index=restaurant_ids,
    columns=restaurant_ids
)

np.fill_diagonal(similarity_matrix.values, 0)
similarity_array = similarity_matrix.to_numpy()
restaurant_position = {
    restaurant_id: position
    for position, restaurant_id in enumerate(restaurant_ids)
}
print("\nItem similarity matrix created.")
print("Similarity matrix shape:", similarity_matrix.shape)


# ==========================================
# 6. PREPARE RESTAURANT METADATA
# ==========================================

restaurant_metadata = (
    restaurants
    .set_index("restaurant_id")
    .loc[restaurant_ids]
)



# ==========================================
# 7. HYBRID RECOMMENDATION FUNCTION
# ==========================================

item_means = train_data.groupby("restaurant_id")["rating"].mean()

# Learn each user's cuisine preference using training ratings only.
training_with_cuisine = train_data.merge(
    restaurants[["restaurant_id", "cuisine"]],
    on="restaurant_id",
    how="left"
)

user_cuisine_means = (
    training_with_cuisine
    .groupby(["user_id", "cuisine"])["rating"]
    .mean()
    .unstack()
)

CF_WEIGHT = 0.70
CONTENT_WEIGHT = 0.30


def recommend_for_user(user_id, top_n=TOP_N):

    if user_id not in user_item_matrix.index:
        raise ValueError(f"Unknown user ID: {user_id}")

    user_ratings = user_item_matrix.loc[user_id].dropna()

    if user_ratings.empty:
        raise ValueError("No training ratings available for this user.")

    rated_items = user_ratings.index.tolist()

    candidate_items = [
        item for item in restaurant_ids
        if item not in rated_items
    ]

    scores = {}

    user_mean = float(user_means.loc[user_id])
    deviations = user_ratings - user_mean
    rated_positions = [
        restaurant_position[rated_item]
        for rated_item in rated_items
    ]
    cuisine_preferences = user_cuisine_means.loc[user_id]

    for item in candidate_items:

        # Collaborative filtering score
        item_position = restaurant_position[item]

        

        similarities = similarity_array[
            item_position, rated_positions
        ]

        denominator = np.abs(similarities).sum()

        if denominator > 0:
            weighted_deviation = np.dot(
                similarities,
                deviations.values
            ) / denominator

            cf_score = user_mean + weighted_deviation

        else:
            cf_score = item_means.get(item, user_mean)
        # Content-based cuisine preference score
        cuisine = restaurant_metadata.loc[item, "cuisine"]

        content_score = cuisine_preferences.get(
            cuisine, user_mean
        )

        if pd.isna(content_score):
            content_score = user_mean

        # Hybrid score
        hybrid_score = (
            CF_WEIGHT * cf_score
            + CONTENT_WEIGHT * content_score
        )

        scores[item] = float(np.clip(hybrid_score, 1, 5))

    ranked_items = sorted(
        scores.items(),
        key=lambda pair: (-pair[1], pair[0])
    )[:top_n]

    recommendations = pd.DataFrame(
        ranked_items,
        columns=["restaurant_id", "predicted_rating"]
    )

    recommendations = recommendations.merge(
        restaurants,
        on="restaurant_id",
        how="left"
    )

    return recommendations

# ==========================================
# 8. REUSABLE EVALUATION FUNCTION
# ==========================================

def evaluate_recommendations(heldout_data):

    precision_scores = []
    recall_scores = []
    ndcg_scores = []

    recommended_items = set()
    evaluated_users = 0

    for user_id, heldout in heldout_data.groupby("user_id"):

        relevant_items = set(
            heldout.loc[
                heldout["rating"] >= RELEVANT_RATING,
                "restaurant_id"
            ]
        )

        if not relevant_items:
            continue

        recommendations = recommend_for_user(
            user_id,
            top_n=TOP_N
        )

        recommended_list = recommendations[
            "restaurant_id"
        ].tolist()

        hits = [
            1 if item in relevant_items else 0
            for item in recommended_list
        ]

        hit_count = sum(hits)

        precision_scores.append(hit_count / TOP_N)
        recall_scores.append(hit_count / len(relevant_items))

        dcg = sum(
            hit / np.log2(position + 2)
            for position, hit in enumerate(hits)
        )

        ideal_hits = min(len(relevant_items), TOP_N)

        idcg = sum(
            1 / np.log2(position + 2)
            for position in range(ideal_hits)
        )

        ndcg_scores.append(dcg / idcg if idcg else 0)

        recommended_items.update(recommended_list)
        evaluated_users += 1

    if evaluated_users == 0:
        raise ValueError("No users with relevant held-out ratings.")

    return {
        "evaluated_users": evaluated_users,
        "precision_at_k": float(np.mean(precision_scores)),
        "recall_at_k": float(np.mean(recall_scores)),
        "ndcg_at_k": float(np.mean(ndcg_scores)),
        "catalog_coverage": (
            len(recommended_items) / len(restaurant_ids)
        )
    }

# ==========================================
# 8C. POPULARITY BASELINE FUNCTION
# ==========================================

def evaluate_popularity_baseline(heldout_data):

    precision_scores = []
    recall_scores = []
    ndcg_scores = []

    recommended_items = set()
    evaluated_users = 0

    # Rank restaurants by number of training ratings
    popularity_scores = (
        train_data
        .groupby("restaurant_id")
        .size()
        .reindex(restaurant_ids, fill_value=0)
        .sort_values(ascending=False)
    )

    for user_id, heldout in heldout_data.groupby("user_id"):

        relevant_items = set(
            heldout.loc[
                heldout["rating"] >= RELEVANT_RATING,
                "restaurant_id"
            ]
        )

        if not relevant_items:
            continue

        # Exclude restaurants already rated by this user
        rated_items = set(
            train_data.loc[
                train_data["user_id"] == user_id,
                "restaurant_id"
            ]
        )

        candidate_items = popularity_scores[
            ~popularity_scores.index.isin(rated_items)
        ]

        recommended_list = (
            candidate_items.head(TOP_N).index.tolist()
        )

        hits = [
            1 if item in relevant_items else 0
            for item in recommended_list
        ]

        hit_count = sum(hits)

        precision_scores.append(hit_count / TOP_N)
        recall_scores.append(hit_count / len(relevant_items))

        dcg = sum(
            hit / np.log2(position + 2)
            for position, hit in enumerate(hits)
        )

        ideal_hits = min(len(relevant_items), TOP_N)

        idcg = sum(
            1 / np.log2(position + 2)
            for position in range(ideal_hits)
        )

        ndcg_scores.append(dcg / idcg if idcg else 0)

        recommended_items.update(recommended_list)
        evaluated_users += 1

    if evaluated_users == 0:
        raise ValueError(
            "No users with relevant held-out ratings."
        )

    return {
        "evaluated_users": evaluated_users,
        "precision_at_k": float(np.mean(precision_scores)),
        "recall_at_k": float(np.mean(recall_scores)),
        "ndcg_at_k": float(np.mean(ndcg_scores)),
        "catalog_coverage": (
            len(recommended_items) / len(restaurant_ids)
        )
    }


# ==========================================
# 8A. VALIDATION-BASED WEIGHT SELECTION
# ==========================================

weight_candidates = [0.50, 0.60, 0.70, 0.80, 0.90]

validation_results_list = []

for cf_weight in weight_candidates:

    CF_WEIGHT = cf_weight
    CONTENT_WEIGHT = 1.0 - cf_weight

    metrics = evaluate_recommendations(validation_data)

    validation_results_list.append({
        "cf_weight": CF_WEIGHT,
        "content_weight": CONTENT_WEIGHT,
        **metrics
    })

validation_results = pd.DataFrame(validation_results_list)

best_row = validation_results.sort_values(
    by=["ndcg_at_k", "precision_at_k"],
    ascending=False
).iloc[0]

CF_WEIGHT = float(best_row["cf_weight"])
CONTENT_WEIGHT = float(best_row["content_weight"])

print("\n========== VALIDATION WEIGHT COMPARISON ==========")
print(validation_results.to_string(index=False))

print("\nSelected CF weight:", CF_WEIGHT)
print("Selected content weight:", CONTENT_WEIGHT)


# ==========================================
# 8B. FINAL TEST EVALUATION
# ==========================================

test_metrics = evaluate_recommendations(test_data)
popularity_metrics = evaluate_popularity_baseline(test_data)

baseline_results = pd.DataFrame([
    {
        "model": "Hybrid Recommender",
        **test_metrics
    },
    {
        "model": "Popularity Baseline",
        **popularity_metrics
    }
])

print("\n========== HYBRID VS POPULARITY BASELINE ==========")
print(baseline_results.to_string(index=False))
baseline_path = OUTPUT_DIR / "recommendation_baseline_comparison.csv"

baseline_results.to_csv(
    baseline_path,
    index=False
)

print("Baseline comparison saved:", baseline_path)
precision_at_k = test_metrics["precision_at_k"]
recall_at_k = test_metrics["recall_at_k"]
ndcg_at_k = test_metrics["ndcg_at_k"]
catalog_coverage = test_metrics["catalog_coverage"]
evaluated_users = test_metrics["evaluated_users"]


# ==========================================
# 9. DISPLAY AND SAVE EVALUATION RESULTS
# ==========================================

validation_path = OUTPUT_DIR / "recommendation_weight_tuning.csv"

validation_results.to_csv(
    validation_path,
    index=False
)

evaluation_results = pd.DataFrame([{
    "k": TOP_N,
    "relevant_rating_threshold": RELEVANT_RATING,
    "evaluated_users": evaluated_users,
    "cf_weight": CF_WEIGHT,
    "content_weight": CONTENT_WEIGHT,
    "precision_at_k": precision_at_k,
    "recall_at_k": recall_at_k,
    "ndcg_at_k": ndcg_at_k,
    "catalog_coverage": catalog_coverage
}])

print("\n========== FINAL TEST EVALUATION ==========")
print(evaluation_results.to_string(index=False))

evaluation_path = OUTPUT_DIR / "recommendation_evaluation.csv"

evaluation_results.to_csv(
    evaluation_path,
    index=False
)


# ==========================================
# 10. SAMPLE USER RECOMMENDATIONS
# ==========================================

sample_user = int(train_data["user_id"].iloc[0])

sample_recommendations = recommend_for_user(
    sample_user,
    top_n=10
)

sample_path = OUTPUT_DIR / "sample_restaurant_recommendations.csv"

sample_recommendations.to_csv(
    sample_path,
    index=False
)

print("\n========== SAMPLE RECOMMENDATIONS ==========")
print("Sample user ID:", sample_user)
print(
    sample_recommendations.to_string(index=False)
)


# ==========================================
# 11. SAVE MODEL ARTIFACT
# ==========================================

model_artifact = {
    "similarity_matrix": similarity_matrix,
    "user_item_matrix": user_item_matrix,
    "user_means": user_means,
    "item_means": item_means,
    "restaurant_metadata": restaurant_metadata,
    "user_cuisine_means": user_cuisine_means,
    "restaurant_ids": restaurant_ids,
    "top_n": TOP_N,
    "relevant_rating_threshold": RELEVANT_RATING,
    "cf_weight": CF_WEIGHT,
    "content_weight": CONTENT_WEIGHT,
    "random_state": RANDOM_STATE
}

model_path = MODEL_DIR / "restaurant_recommendation.joblib"

joblib.dump(model_artifact, model_path)

print("\n========== OUTPUTS SAVED ==========")
print("Evaluation:", evaluation_path)
print("Sample recommendations:", sample_path)
print("Model artifact:", model_path)
print("\nRestaurant recommendation pipeline completed.")
