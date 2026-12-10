
from pathlib import Path
import json

from support_rag import retrieve_documents


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[1]

HELP_CENTER_PATH = BASE_DIR / "data" / "help_center.json"


# ==========================================
# 2. LOAD POLICY DOCUMENTS
# ==========================================

with open(HELP_CENTER_PATH, "r", encoding="utf-8") as file:
    documents = json.load(file)

document_lookup = {
    document["doc_id"]: document["text"]
    for document in documents
}


# ==========================================
# 3. GENERATE SUPPORT ANSWER
# ==========================================

def generate_support_answer(question):

    retrieved_documents = retrieve_documents(
        question,
        top_k=3
    )

    if not retrieved_documents:
        return {
            "question": question,
            "answer": "I could not find a relevant support policy.",
            "sources": []
        }

    # Ignore zero-similarity results
    relevant_documents = [
        document
        for document in retrieved_documents
        if document["score"] > 0
    ]

    if not relevant_documents:
        return {
            "question": question,
            "answer": (
                "I could not find a relevant policy "
                "for your question. Please contact support."
            ),
            "sources": []
        }

    # Use the highest-ranked relevant policy
    best_document = relevant_documents[0]

    policy_id = best_document["doc_id"]

    policy_text = document_lookup[policy_id]

    answer = (
        f"Based on policy {policy_id}: "
        f"{policy_text}"
    )

    return {
        "question": question,
        "answer": answer,
        "sources": [policy_id]
    }


# ==========================================
# 4. TEST SUPPORT ANSWERS
# ==========================================

if __name__ == "__main__":

    test_questions = [
        "I never received my food. Can I get a refund?",
        "My delivery is very late. What compensation can I get?",
        "I want to delete my account.",
        "The food I received was spoiled. Can I complain?",
        "Can I use two promo codes together?"
    ]

    print("\n========== CUSTOMER SUPPORT ANSWERS ==========")

    for question in test_questions:

        result = generate_support_answer(question)

        print("\nCustomer:", result["question"])

        print("Support:", result["answer"])

        print("Sources:", result["sources"])

        print("-" * 60)
