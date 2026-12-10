
from pathlib import Path
import json

import pandas as pd

from support_answer import generate_support_answer


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[1]

GOLDEN_SET_PATH = BASE_DIR / "data" / "golden_set.json"

OUTPUT_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "rag_answer_evaluation.csv"
)


# ==========================================
# 2. LOAD GOLDEN SET
# ==========================================

with open(GOLDEN_SET_PATH, "r", encoding="utf-8") as file:
    golden_set = json.load(file)


# ==========================================
# 3. EVALUATE GENERATED ANSWERS
# ==========================================

evaluation_results = []

for test_case in golden_set:

    question = test_case["question"]

    expected_doc_id = test_case["expected_doc_id"]

    generated_result = generate_support_answer(question)

    retrieved_sources = generated_result["sources"]

    source_match = int(
        expected_doc_id in retrieved_sources
    )

    evaluation_results.append({

        "question": question,

        "expected_doc_id": expected_doc_id,

        "retrieved_sources": ", ".join(retrieved_sources),

        "source_match": source_match,

        "generated_answer": generated_result["answer"]
    })


# ==========================================
# 4. CALCULATE ANSWER GROUNDING METRIC
# ==========================================

evaluation_df = pd.DataFrame(evaluation_results)

source_accuracy = evaluation_df["source_match"].mean()

total_questions = len(evaluation_df)

correct_sources = int(evaluation_df["source_match"].sum())


# ==========================================
# 5. SAVE EVALUATION REPORT
# ==========================================

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

evaluation_df.to_csv(
    OUTPUT_PATH,
    index=False
)


# ==========================================
# 6. DISPLAY RESULTS
# ==========================================

print("\n========== ANSWER GENERATION EVALUATION ==========")

print("Total questions:", total_questions)

print("Correct source matches:", correct_sources)

print("Incorrect source matches:", total_questions - correct_sources)

print("Source accuracy:", round(source_accuracy, 4))

print("\n========== SAMPLE RESULTS ==========")

print(
    evaluation_df[
        [
            "expected_doc_id",
            "retrieved_sources",
            "source_match"
        ]
    ].to_string(index=False)
)

print("\nEvaluation report saved:", OUTPUT_PATH)
