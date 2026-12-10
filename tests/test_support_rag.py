import sys
from pathlib import Path

# Add project src directory to Python path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"

sys.path.insert(0, str(SRC_DIR))

from support_rag import retrieve_documents
from support_answer import generate_support_answer


def test_retrieval_returns_documents():
    question = "I never received my food. Can I get a refund?"

    results = retrieve_documents(question, top_k=3)

    assert len(results) > 0
    assert len(results) <= 3


def test_missing_item_policy_is_retrieved():
    question = "I never received the paneer roll I paid for, can I get compensated?"

    results = retrieve_documents(question, top_k=1)

    assert results[0]["doc_id"] == "ZPOL-RF-01"


def test_cancelled_order_refund_policy_is_retrieved():
    question = "How long until my cancelled order's money comes back?"

    results = retrieve_documents(question, top_k=1)

    assert results[0]["doc_id"] == "ZPOL-RF-02"


def test_exact_policy_id_lookup():
    question = "What does ZPOL-GC-04 say?"

    results = retrieve_documents(question, top_k=1)

    assert results[0]["doc_id"] == "ZPOL-GC-04"


def test_support_answer_contains_policy_source():
    question = "I want to delete my account."

    result = generate_support_answer(question)

    assert result["answer"]
    assert "ZPOL-AC-01" in result["sources"]


def test_unknown_query_returns_valid_response():
    question = "Can you explain an unrelated topic?"

    result = generate_support_answer(question)

    assert "answer" in result
    assert "sources" in result
    assert isinstance(result["sources"], list)