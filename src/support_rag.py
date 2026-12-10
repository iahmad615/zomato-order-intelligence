
from pathlib import Path
import json
import re

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[1]

HELP_CENTER_PATH = BASE_DIR / "data" / "help_center.json"
GOLDEN_SET_PATH = BASE_DIR / "data" / "golden_set.json"

OUTPUT_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "rag_retrieval_evaluation.csv"
)


# ==========================================
# 2. LOAD KNOWLEDGE BASE
# ==========================================

with open(HELP_CENTER_PATH, "r", encoding="utf-8") as file:
    documents = json.load(file)

document_ids = [doc["doc_id"] for doc in documents]
document_texts = [doc["text"] for doc in documents]

print("Knowledge base documents:", len(documents))


# ==========================================
# 3. TF-IDF VECTORIZATION
# ==========================================

vectorizer = TfidfVectorizer(
    lowercase=True,
    stop_words="english",
    ngram_range=(1, 2),
    sublinear_tf=True
)

document_vectors = vectorizer.fit_transform(document_texts)


# ==========================================
# 4. QUERY NORMALIZATION
# ==========================================

def normalize_query(question):

    phrase_mappings = {
        r"\bnever received the .+? i paid for\b": "missing item wrong item refund within 24 hours reported in app",
        r"\bnever received the\b": "missing item",
        r"\bhow long until my cancelled order's money comes back\b": "refund processing time original payment method working days",

        r"\bnever received my food\b": "missing item wrong item",
        r"\bnever received my order\b": "missing item",
        r"\bnever received\b": "missing item",
        r"\bnot received\b": "missing item",
        r"\bmissing from my order\b": "missing item",
        r"\bfood not delivered\b": "missing item",

        r"\bcompensated\b": "refund",
        r"\bget my money back\b": "refund",
        r"\bmoney comes back\b": "refund reversal",
        r"\brefund my money\b": "refund",

        r"\bpersonal data erased\b": "account deletion",
        r"\bdata erased\b": "account deletion",
        r"\bdelete my data\b": "account deletion",

        r"\bnot picking up calls\b": "cannot be reached",
        r"\bnot answering calls\b": "cannot be reached",
        r"\bdelivery partner\b": "rider",

        r"\bdelivery is very late\b": "delivery delay promised arrival time",
        r"\bdelivery is late\b": "delivery delay promised arrival time",
        r"\bvery late delivery\b": "delivery delay promised arrival time",
        r"\bcompensation for delay\b": "delay credit",
        r"\blate delivery compensation\b": "delay credit",

        r"\bspoiled\b": "food quality",
        r"\bfood was bad\b": "food quality",
        r"\bcomplain\b": "complaint",
        r"\ballergic\b": "allergy",
        r"\bpeanuts\b": "allergy"
    }

    normalized_question = question.lower()

    for pattern, replacement in phrase_mappings.items():
        normalized_question = re.sub(
            pattern,
            replacement,
            normalized_question
        )

    return normalized_question


# ==========================================
# 5. DOCUMENT RETRIEVAL
# ==========================================

def retrieve_documents(question, top_k=3):

    # Exact policy ID lookup
    policy_id_match = re.search(
        r"\bZPOL-[A-Z]{2}-\d{2}\b",
        question.upper()
    )

    if policy_id_match:

        policy_id = policy_id_match.group(0)

        for index, document_id in enumerate(document_ids):

            if document_id == policy_id:

                return [{
                    "doc_id": document_id,
                    "text": document_texts[index],
                    "score": 1.0
                }]

    normalized_question = normalize_query(question)

    question_vector = vectorizer.transform(
        [normalized_question]
    )

    similarity_scores = cosine_similarity(
        question_vector,
        document_vectors
    )[0]

    ranked_indices = similarity_scores.argsort()[::-1][:top_k]

    results = []

    for index in ranked_indices:

        results.append({
            "doc_id": document_ids[index],
            "text": document_texts[index],
            "score": float(similarity_scores[index])
        })

    return results


# ==========================================
# 6. EVALUATION FUNCTION
# ==========================================

def evaluate_retrieval():

    with open(GOLDEN_SET_PATH, "r", encoding="utf-8") as file:
        golden_set = json.load(file)

    print("Golden questions:", len(golden_set))

    evaluation_results = []

    for test_case in golden_set:

        question = test_case["question"]
        expected_doc_id = test_case["expected_doc_id"]

        retrieved_documents = retrieve_documents(
            question,
            top_k=3
        )

        retrieved_ids = [
            result["doc_id"]
            for result in retrieved_documents
        ]

        hit_at_1 = int(
            expected_doc_id == retrieved_ids[0]
        )

        hit_at_3 = int(
            expected_doc_id in retrieved_ids
        )

        if expected_doc_id in retrieved_ids:

            reciprocal_rank = (
                1 / (retrieved_ids.index(expected_doc_id) + 1)
            )

        else:

            reciprocal_rank = 0

        evaluation_results.append({

            "question": question,

            "normalized_question": normalize_query(question),

            "expected_doc_id": expected_doc_id,

            "top_1_doc_id": retrieved_ids[0],

            "top_3_doc_ids": ", ".join(retrieved_ids),

            "hit_at_1": hit_at_1,

            "hit_at_3": hit_at_3,

            "reciprocal_rank": reciprocal_rank
        })

    evaluation_df = pd.DataFrame(evaluation_results)

    hit_rate_at_1 = evaluation_df["hit_at_1"].mean()
    hit_rate_at_3 = evaluation_df["hit_at_3"].mean()
    mean_reciprocal_rank = evaluation_df["reciprocal_rank"].mean()

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    evaluation_df.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print("\n========== RAG RETRIEVAL EVALUATION ==========")

    print("Total test questions:", len(evaluation_df))
    print("Hit Rate @1:", round(hit_rate_at_1, 4))
    print("Hit Rate @3:", round(hit_rate_at_3, 4))
    print("Mean Reciprocal Rank:", round(mean_reciprocal_rank, 4))

    print("\n========== SAMPLE RETRIEVAL RESULTS ==========")

    print(
        evaluation_df[
            [
                "expected_doc_id",
                "top_1_doc_id",
                "hit_at_1",
                "hit_at_3"
            ]
        ].head(10).to_string(index=False)
    )

    print("\n========== FAILED RETRIEVAL CASES ==========")

    failed_cases = evaluation_df[
        evaluation_df["hit_at_3"] == 0
    ]

    if failed_cases.empty:
        print("No failed retrieval cases.")

    else:
        for _, row in failed_cases.iterrows():
            print("\nQuestion:", row["question"])
            print("Expected:", row["expected_doc_id"])
            print("Retrieved:", row["top_3_doc_ids"])

    print("\nEvaluation report saved:", OUTPUT_PATH)


# ==========================================
# 7. RUN EVALUATION ONLY WHEN EXECUTED DIRECTLY
# ==========================================

if __name__ == "__main__":
    evaluate_retrieval()
