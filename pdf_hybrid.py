
import re

from rank_bm25 import BM25Okapi
from query_rewriter import rewrite_queries
from vector_store import client, model, COLLECTION_NAME


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def load_chunks():
    """Read indexed chunks from Qdrant."""
    documents = []
    offset = None

    while True:
        points, offset = client.scroll(
            collection_name=COLLECTION_NAME,
            limit=100,
            offset=offset,
            with_payload=True,
            with_vectors=False
        )

        for point in points:
            data = point.payload or {}

            if not data.get("text"):
                continue

            documents.append({
                "id": str(point.id),
                "text": data["text"],
                "source": data.get("source", "Unknown"),
                "page": data.get("page", 0)
            })

        if offset is None:
            break

    return documents


def hybrid_pdf_search(question, top_k=3):

    if not question.strip() or top_k <= 0:
        return []

    documents = load_chunks()

    if not documents:
        return []

    # Build a keyword index over PDF chunks
    tokenized = [
        tokenize(doc["text"]) for doc in documents
    ]

    bm25 = BM25Okapi(tokenized)

    # Keep documents accessible by ID
    doc_map = {
        doc["id"]: doc for doc in documents
    }

    rrf_scores = {}
    candidate_count = max(10, top_k * 3)

    # Search using the original and expanded questions
    for query in rewrite_queries(question):

        # 1. BM25 keyword search
        bm25_scores = bm25.get_scores(tokenize(query))

        ranked_bm25 = sorted(
            range(len(documents)),
            key=lambda i: float(bm25_scores[i]),
            reverse=True
        )

        ranked_bm25 = [
            i for i in ranked_bm25
            if bm25_scores[i] > 0
        ][:candidate_count]

        for rank, i in enumerate(ranked_bm25, 1):
            doc_id = documents[i]["id"]
            rrf_scores[doc_id] = (
                rrf_scores.get(doc_id, 0)
                + 1 / (60 + rank)
            )

        # 2. Qdrant semantic search
        vector = model.encode(
            query,
            normalize_embeddings=True
        )

        response = client.query_points(
            collection_name=COLLECTION_NAME,
            query=vector.tolist(),
            limit=candidate_count,
            with_payload=False
        )

        for rank, point in enumerate(response.points, 1):
            doc_id = str(point.id)
            rrf_scores[doc_id] = (
                rrf_scores.get(doc_id, 0)
                + 1 / (60 + rank)
            )

    # 3. Combine rankings using RRF
    ranked = sorted(
        rrf_scores.items(),
        key=lambda item: (-item[1], item[0])
    )

    return [
        {
            **doc_map[doc_id],
            "rrf_score": round(score, 4)
        }
        for doc_id, score in ranked[:top_k]
    ]
