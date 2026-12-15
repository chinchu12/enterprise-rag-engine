
from pdf_hybrid import hybrid_pdf_search
from reranker import reranker


def rerank_pdf_search(question, top_k=3):

    if not question.strip() or top_k <= 0:
        return []

    # 1. Retrieve multiple candidate chunks
    candidates = hybrid_pdf_search(
        question,
        top_k=max(10, top_k * 3)
    )

    if not candidates:
        return []

    # 2. Compare the question with each chunk
    pairs = [
        (question, chunk["text"])
        for chunk in candidates
    ]

    # 3. Get AI relevance scores
    scores = reranker.predict(pairs)

    # 4. Sort candidates by reranker score
    ranked = sorted(
        [
            {
                **chunk,
                "rerank_score": float(score)
            }
            for chunk, score in zip(candidates, scores)
        ],
        key=lambda item: item["rerank_score"],
        reverse=True
    )

    return ranked[:top_k]
