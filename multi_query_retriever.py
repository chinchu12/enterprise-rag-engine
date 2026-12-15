
from query_rewriter import rewrite_queries
from bm25_retriever import search_bm25
from semantic_retriever import search_semantic


def multi_query_search(query, top_k=3):
    if not query.strip() or top_k <= 0:
        return []

    queries = rewrite_queries(query)
    scores = {}

    for rewritten_query in queries:

        # Search using both methods
        for search_function in [search_bm25, search_semantic]:

            results = search_function(
                rewritten_query,
                top_k=top_k
            )

            # Combine rankings using RRF
            for rank, (doc_id, _) in enumerate(
                results, start=1
            ):
                scores[doc_id] = scores.get(doc_id, 0) + (
                    1 / (60 + rank)
                )

    ranked = sorted(
        scores.items(),
        key=lambda item: (-item[1], item[0])
    )

    return ranked[:top_k]


if __name__ == "__main__":

    question = "How many holidays do staff get?"

    print("Original question:", question)

    print("\nGenerated queries:")
    for q in rewrite_queries(question):
        print("-", q)

    print("\nFinal hybrid results:")
    for doc_id, score in multi_query_search(question):
        print(f"{doc_id}: {score:.4f}")
