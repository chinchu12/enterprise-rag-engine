
from retriever import search_documents
from bm25_retriever import search_bm25
from semantic_retriever import search_semantic
from multi_query_retriever import multi_query_search
from reranker import rerank_documents


TEST_CASES = [
    ("password", "IT-201"),
    ("annual leave", "HR-101"),
    ("P1", "OPS-301"),
    ("How many holidays do staff get?", "HR-101")
]


def evaluate(name, search_fn):
    correct = 0

    print(f"\nEvaluating {name}")

    for question, expected in TEST_CASES:
        results = search_fn(question)

        # Some retrievers return (doc_id, score)
        predicted = results[0] if results else None

        if isinstance(predicted, tuple):
            predicted = predicted[0]

        if predicted == expected:
            correct += 1
            print(f"PASS: {question}")
        else:
            print(f"FAIL: {question} -> {predicted}")

    accuracy = correct / len(TEST_CASES)

    print(f"Hit@1: {accuracy:.0%}")
    return accuracy


methods = {
    "Basic": lambda q: search_documents(q),
    "BM25": lambda q: search_bm25(q, top_k=3),
    "Semantic": lambda q: search_semantic(q, top_k=3),
    "Hybrid RRF": lambda q: multi_query_search(q, top_k=3),
    "Reranked": lambda q: rerank_documents(q, top_k=3)
}


if __name__ == "__main__":
    print("RAG RETRIEVAL EVALUATION")

    for name, function in methods.items():
        evaluate(name, function)
