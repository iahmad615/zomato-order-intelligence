# Restaurant Recommendation System — Model Documentation

## 1. Project Overview

This module recommends restaurants to users based on their historical ratings and cuisine preferences.

A hybrid recommendation approach combines item-item Collaborative Filtering with cuisine-based Content Filtering. The goal is to recommend restaurants that users may prefer while evaluating recommendation quality against a popularity-based baseline.

The project uses synthetic data generated for the Zomato Order Intelligence capstone. It does not use actual Zomato customer or restaurant interaction records.

## 2. Dataset

- Restaurant metadata source: `data/restaurants.csv`
- User interaction source: `data/interactions.csv`
- Total restaurant records: 240
- Unique users: 2,996
- Total rating interactions: 19,694
- Restaurants with rating interactions: 80
- Rating scale: 1 to 5
- Relevant rating threshold: 4 or higher

The interaction dataset contains synthetic user IDs. These IDs do not represent the customer IDs in `customers.csv`, so the two datasets were not joined.

Only restaurants with historical rating interactions are included in the current recommendation model.

## 3. Recommendation Features and Inputs

The recommendation system uses:

| Input | Description |
|---|---|
| `user_id` | Identifier of an interaction-panel user |
| `restaurant_id` | Restaurant identifier |
| `rating` | Historical user rating |
| `cuisine` | Restaurant cuisine category |
| `rating` (metadata) | Restaurant's synthetic rating |
| `avg_prep_min` | Average preparation time |
| `price_tier` | Restaurant price category |

User and restaurant identifiers are used for matching records, not as preference features.

## 4. Preprocessing and Data Validation

- Validated required columns and data types.
- Checked missing values and unmatched restaurant IDs.
- Used a deterministic train-validation-test split.
- Constructed a user-item rating matrix using training interactions only.
- Calculated item similarities using training data to avoid evaluation leakage.
- Excluded restaurants already rated by a user from that user's recommendation candidates.

The dataset was divided into:

| Dataset | Interactions |
|---|---:|
| Training | 13,131 |
| Validation | 3,241 |
| Testing | 3,322 |

Random state: 42

## 5. Recommendation Method

The system uses a hybrid recommendation approach.

### 5.1 Collaborative Filtering

Item-item Collaborative Filtering uses cosine similarity between restaurant rating patterns.

The model considers a user's historical ratings and similarity between restaurants to estimate ratings for unrated restaurants.

Training item means are used as a fallback when similarity-based scoring is unavailable.

### 5.2 Content-Based Filtering

Content-based scoring uses the user's historical average ratings for different cuisine categories.

Cuisine preferences are calculated using training interactions only.

When a cuisine preference is unavailable, the user's training rating mean is used as a fallback.

### 5.3 Hybrid Score

The final predicted rating combines the two scores:

`Hybrid Score = (CF Weight × CF Score) + (Content Weight × Content Score)`

The resulting score is clipped to the rating range of 1 to 5.

The model ranks candidate restaurants by predicted rating and returns the top recommendations.

## 6. Hyperparameter Selection

The collaborative filtering and content-based weights were evaluated on the validation dataset.

| CF Weight | Content Weight | Precision@5 | Recall@5 | NDCG@5 |
|---:|---:|---:|---:|---:|
| 0.5 | 0.5 | 0.038735 | 0.186759 | 0.112311 |
| 0.6 | 0.4 | 0.038340 | 0.184783 | 0.111572 |
| 0.7 | 0.3 | 0.038142 | 0.183794 | 0.111060 |
| 0.8 | 0.2 | 0.038340 | 0.184289 | 0.110854 |
| 0.9 | 0.1 | 0.038933 | 0.187747 | 0.113859 |

The selected configuration is:

- Collaborative Filtering weight: 0.9
- Content Filtering weight: 0.1
- Top-N recommendations: 5
- Relevant rating threshold: 4

The weights were selected using validation NDCG@5.

## 7. Evaluation Metrics

The system uses the following ranking metrics:

- Precision@5: Fraction of the top five recommendations that are relevant.
- Recall@5: Fraction of relevant held-out restaurants retrieved in the top five.
- NDCG@5: Ranking quality with higher importance given to relevant items appearing earlier.
- Catalog Coverage: Fraction of the available restaurant catalog recommended across evaluated users.

Relevant held-out ratings are those with a rating of 4 or higher.

## 8. Hybrid Model vs Popularity Baseline

Both approaches were evaluated on the same 1,050 test users.

| Metric | Hybrid Recommender | Popularity Baseline |
|---|---:|---:|
| Evaluated users | 1,050 | 1,050 |
| Precision@5 | 0.034857 | 0.010286 |
| Recall@5 | 0.167143 | 0.049048 |
| NDCG@5 | 0.102255 | 0.029062 |
| Catalog Coverage | 1.00 | 0.10 |

The hybrid recommender achieved approximately 3.39 times the Precision@5 of the popularity baseline.

It also achieved higher Recall@5, NDCG@5, and catalog coverage.

These results indicate an improvement over the popularity baseline on this synthetic test dataset. However, the absolute ranking metrics remain modest and should not be interpreted as evidence of production readiness.

## 9. Saved Outputs

- `data/processed/recommendation_weight_tuning.csv`
- `data/processed/recommendation_evaluation.csv`
- `data/processed/recommendation_baseline_comparison.csv`
- `data/processed/sample_restaurant_recommendations.csv`
- `models/restaurant_recommendation.joblib`

## 10. Model Persistence and Verification

The saved Joblib artifact contains:

- Item-item similarity matrix
- User-item rating matrix
- User rating means
- Restaurant rating means
- Restaurant metadata
- User cuisine preference matrix
- Restaurant identifiers
- Top-N configuration
- Relevant rating threshold
- Selected hybrid weights
- Random state

The artifact was successfully loaded using Joblib.

A standalone prediction test using the loaded artifact generated five recommendations for user 1.

The predicted restaurant IDs and scores matched the recommendations generated by the original pipeline, confirming that the saved model state can reproduce the tested output.

## 11. Limitations and Responsible Use

- The dataset is synthetic and does not represent actual Zomato users or restaurant activity.
- Only 80 of the 240 restaurant records have interaction history in the current model.
- The interaction matrix is sparse, which limits the available rating information.
- New users and restaurants without interaction history may face cold-start limitations.
- Cuisine-based preferences use a limited set of metadata features.
- Recommendation scores are estimates, not guarantees of user satisfaction.
- Evaluation results should be validated on representative real-world data before deployment.
- User IDs in the interaction dataset must not be treated as customer IDs from the segmentation dataset.

## 12. Conclusion

The restaurant recommendation module successfully implements a hybrid recommendation system combining item-item Collaborative Filtering and cuisine-based Content Filtering.

The selected model uses 90% Collaborative Filtering and 10% Content Filtering, based on validation NDCG@5.

On the held-out test users, the hybrid model outperformed the popularity baseline across the reported ranking metrics and achieved 100% catalog coverage.

The saved model artifact was successfully reloaded and tested through standalone recommendation generation, providing a reproducible foundation for further recommendation experiments within the Zomato Order Intelligence capstone.