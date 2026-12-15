
from sentence_transformers import SentenceTransformer
from retriever import DOCUMENTS


# STEP 1: Load our pretrained embedding model
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)


# STEP 2: Get our company documents
doc_ids = list(DOCUMENTS.keys())
doc_texts = list(DOCUMENTS.values())


# STEP 3: Convert documents into embeddings
doc_embeddings = model.encode(
    doc_texts,
    normalize_embeddings=True
)


# STEP 4: Create our semantic search function
def search_semantic(query, top_k=3):

    if not query.strip() or top_k <= 0:
        return []

    # Convert the user's question into numbers
    query_embedding = model.encode(
        query,
        normalize_embeddings=True
    )

    # Compare question against all documents
    scores = doc_embeddings @ query_embedding

    # Combine document IDs with scores
    results = list(zip(doc_ids, scores))

    # Highest similarity first
    results.sort(
        key=lambda item: float(item[1]),
        reverse=True
    )

    return [
        (doc_id, round(float(score), 3))
        for doc_id, score in results[:top_k]
    ]


# STEP 5: Test our semantic search
if __name__ == "__main__":

    questions = [
        "password",
        "annual leave",
        "P1",
        "How many holidays do staff get?"
    ]

    for question in questions:

        print("\nQuestion:", question)

        results = search_semantic(question)

        for rank, (doc_id, score) in enumerate(
            results, start=1
        ):
            print(
                f"{rank}. {doc_id} | "
                f"Similarity: {score:.3f}"
            )
