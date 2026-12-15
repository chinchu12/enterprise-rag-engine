
from bm25_retriever import search_bm25
from semantic_retriever import search_semantic


def hybrid_search(query, top_k=3):
    bm25_results = search_bm25(query, top_k)
    semantic_results = search_semantic(query, top_k)

    scores = {}

    # Reciprocal Rank Fusion (RRF)
    for results in [bm25_results, semantic_results]:
        for rank, (doc_id, _) in enumerate(results, start=1):
            scores[doc_id] = scores.get(doc_id, 0) + (
                1 / (60 + rank)
            )

    ranked = sorted(
        scores.items(),
        key=lambda item: item[1],
        reverse=True
    )

    return ranked[:top_k]


if __name__ == "__main__":
    question = "How many holidays do staff get?"

    print("Question:", question)
    print("Hybrid results:", hybrid_search(question))
