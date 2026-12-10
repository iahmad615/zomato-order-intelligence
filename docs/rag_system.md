# Customer Support RAG System

## 1. Project Overview

The Customer Support RAG System retrieves relevant policy
documents from a structured help-center knowledge base and
generates policy-grounded, extractive support responses.

The system uses TF-IDF vectorization and cosine similarity
for document retrieval.

It is a retrieval-based, template-driven system. It does not
use a generative LLM.

## 2. Knowledge Base

- Knowledge-base documents: 18
- Golden evaluation questions: 16
- Customer support tickets: 600
- Policy identifiers: ZPOL-based document IDs

## 3. System Architecture

1. Load help-center policy documents.
2. Normalize customer queries.
3. Apply phrase-based query expansion.
4. Convert documents and queries into TF-IDF vectors.
5. Calculate cosine similarity.
6. Retrieve the highest-ranked policy documents.
7. Generate a template-based answer using the top-ranked policy.
8. Return the answer with its source policy ID.

## 4. Retrieval Configuration

The TF-IDF vectorizer uses:

- Lowercase text normalization
- English stop-word removal
- Unigrams and bigrams
- Sublinear term frequency scaling

Cosine similarity is used to rank retrieved documents.

Exact policy ID lookup is also supported.

## 5. Evaluation Methodology

The retrieval system is evaluated using a golden dataset
containing 16 questions and their expected policy IDs.

Metrics:

- Hit Rate @1: Expected document appears at rank 1.
- Hit Rate @3: Expected document appears in top 3.
- Mean Reciprocal Rank (MRR): Measures the ranking position
  of the expected document.

Answer generation evaluation checks whether the expected
policy ID appears in the returned source list.

## 6. Evaluation Results

| Metric | Result |
|---|---:|
| Total golden questions | 16 |
| Retrieval Hit Rate @1 | 100% |
| Retrieval Hit Rate @3 | 100% |
| Mean Reciprocal Rank | 1.0000 |
| Correct answer source matches | 16 |
| Answer source accuracy | 100% |

## 7. Generated Outputs

- data/processed/rag_retrieval_evaluation.csv
- data/processed/rag_answer_evaluation.csv

## 8. Implementation Files

- src/support_rag.py
- src/support_answer.py
- src/evaluate_support_answers.py

## 9. Limitations

- Evaluation uses only 16 golden questions.
- The knowledge base contains 18 policy documents.
- TF-IDF relies on lexical similarity rather than deep
  semantic understanding.
- Phrase-based query expansion is dependent on predefined
  mappings.
- The answer generator uses templates and retrieved policy
  text; it is not an LLM-based generator.
- A correct retrieval benchmark does not guarantee
  correctness on unseen customer queries.
- Some policies depend on order-specific conditions.
  The system must not assume those conditions without
  sufficient information.

## 10. Future Improvements

- Expand the golden evaluation dataset.
- Test paraphrased and previously unseen customer queries.
- Add automated unit and integration tests.
- Improve ambiguity handling for conditional policies.
- Explore semantic embeddings and hybrid retrieval.
- Add monitoring for retrieval quality and unsupported answers.

## 11. Conclusion

The implemented system successfully retrieved the expected
policy at rank 1 for all 16 questions in the current golden
evaluation dataset.

The results demonstrate successful performance on this
test set. Broader evaluation is required before making
claims about production-level reliability.