
from sentence_transformers import CrossEncoder

from retriever import DOCUMENTS
from multi_query_retriever import multi_query_search


# Load our reranking model
reranker = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L6-v2"
)


def rerank_documents(query, top_k=3):

    # Step 1: Retrieve documents
    results = multi_query_search(query, top_k=3)

    if not results:
        return []

    # Step 2: Prepare question-document pairs
    pairs = [
        (query, DOCUMENTS[doc_id])
        for doc_id, _ in results
    ]

    # Step 3: Score relevance using AI
    scores = reranker.predict(pairs)

    # Step 4: Rank by the new scores
    ranked = sorted(
        zip(results, scores),
        key=lambda item: float(item[1]),
        reverse=True
    )

    return [
        (doc_id, round(float(score), 3))
        for (doc_id, _), score in ranked[:top_k]
    ]


if __name__ == "__main__":

    question = "How many holidays do staff get?"

    print("Question:", question)

    print("\nBefore Reranking:")
    print(multi_query_search(question))

    print("\nAfter Reranking:")
    print(rerank_documents(question))
