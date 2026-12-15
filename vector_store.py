
from pathlib import Path
from uuid import uuid5, NAMESPACE_URL

from qdrant_client import QdrantClient, models
from semantic_retriever import model


# Store database files inside our project
DB_PATH = Path(__file__).parent / "qdrant_storage"

COLLECTION_NAME = "company_documents"

client = QdrantClient(path=str(DB_PATH))


# Create our collection only if it doesn't exist
if not client.collection_exists(COLLECTION_NAME):
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=models.VectorParams(
            size=384,
            distance=models.Distance.COSINE
        )
    )


def save_chunks(chunks):
    if not chunks:
        return 0

    # Convert text chunks into embeddings
    texts = [chunk["text"] for chunk in chunks]

    embeddings = model.encode(
        texts,
        normalize_embeddings=True
    )

    points = []

    for chunk, embedding in zip(chunks, embeddings):
        # Create a repeatable unique point ID
        point_id = str(
            uuid5(NAMESPACE_URL, chunk["id"])
        )

        points.append(
            models.PointStruct(
                id=point_id,
                vector=embedding.tolist(),
                payload={
                    "text": chunk["text"],
                    "source": chunk["source"],
                    "page": chunk["page"],
                    "chunk_id": chunk["id"]
                }
            )
        )
      # Remove old chunks from this PDF before indexing
    delete_chunks_by_source(chunks[0]["source"])

    # Save the embeddings and their source details
    client.upsert(
        collection_name=COLLECTION_NAME,
        points=points
    )

    return len(points)



def search_chunks(query, top_k=3):

    if not query.strip() or top_k <= 0:
        return []

    # Convert the question into a vector
    query_vector = model.encode(
        query,
        normalize_embeddings=True
    )

    # Search our Qdrant collection
    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector.tolist(),
        limit=top_k,
        with_payload=True
    )

    # Return matching text and source details
    return [
        {
            "text": point.payload["text"],
            "source": point.payload["source"],
            "page": point.payload["page"],
            "score": round(float(point.score), 3)
        }
        for point in results.points
    ]


def delete_chunks_by_source(filename):
    if not filename.strip():
        return

    client.delete(
        collection_name=COLLECTION_NAME,
        points_selector=models.FilterSelector(
            filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="source",
                        match=models.MatchValue(
                            value=filename
                        )
                    )
                ]
            )
        ),
        wait=True
    )



def list_indexed_documents():
    documents = set()
    offset = None

    while True:
        points, offset = client.scroll(
            collection_name=COLLECTION_NAME,
            limit=100,
            offset=offset,
            with_payload=["source"],
            with_vectors=False,
        )

        for point in points:
            source = point.payload.get("source")

            if source:
                documents.add(source)

        if offset is None:
            break

    return sorted(documents)


