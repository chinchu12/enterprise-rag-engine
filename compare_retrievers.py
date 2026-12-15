
from retriever import search_documents
from bm25_retriever import search_bm25


# Our evaluation questions
test_cases = [
    ("password", "IT-201"),
    ("annual leave", "HR-101"),
    ("P1", "OPS-301"),
    ("How many holidays do staff get?", "HR-101")
]


def evaluate(search_function, name):

    correct = 0

    print(f"\nEvaluating: {name}")

    for question, expected_id in test_cases:

        results = search_function(question)

        # BM25 returns (document_id, score) pairs
        if name == "BM25":
            results = [doc_id for doc_id, score in results]

        if expected_id in results:
            correct += 1
            print(f"PASS: {question}")
        else:
            print(f"FAIL: {question}")

    hit_rate = correct / len(test_cases)

    print(f"{name} Hit Rate: {hit_rate:.0%}")

    return hit_rate


# Compare both retrieval methods
basic_score = evaluate(
    search_documents,
    "Basic Search"
)

bm25_score = evaluate(
    search_bm25,
    "BM25"
)

print("\nFinal Comparison")
print(f"Basic Search: {basic_score:.0%}")
print(f"BM25 Search: {bm25_score:.0%}")
