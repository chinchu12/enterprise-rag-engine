
from qdrant_client import models

from vector_store import (
    client,
    COLLECTION_NAME,
    save_chunks,
    delete_chunks_by_source,
)


TEST_SOURCE = "__reindex_test__.pdf"


def get_test_chunks():
    points, _ = client.scroll(
        collection_name=COLLECTION_NAME,
        scroll_filter=models.Filter(
            must=[
                models.FieldCondition(
                    key="source",
                    match=models.MatchValue(
                        value=TEST_SOURCE
                    )
                )
            ]
        ),
        limit=100,
        with_payload=True,
    )
    return points


try:
    # First version: 2 chunks
    save_chunks([
        {
            "id": f"{TEST_SOURCE}-p1-c0",
            "text": "Original document content.",
            "source": TEST_SOURCE,
            "page": 1,
        },
        {
            "id": f"{TEST_SOURCE}-p1-c1",
            "text": "Outdated information.",
            "source": TEST_SOURCE,
            "page": 1,
        },
    ])

    before = len(get_test_chunks())

    # Updated version: only 1 chunk
    save_chunks([
        {
            "id": f"{TEST_SOURCE}-p1-c0",
            "text": "Updated document content.",
            "source": TEST_SOURCE,
            "page": 1,
        },
    ])

    updated_chunks = get_test_chunks()
    after = len(updated_chunks)

    content_correct = (
        after == 1
        and updated_chunks[0].payload["text"]
        == "Updated document content."
    )

    print(f"Before update: {before} chunks")
    print(f"After update: {after} chunks")

    if before == 2 and content_correct:
        print("PASS: Old chunks were replaced!")
    else:
        print("FAIL: Re-indexing needs investigation.")

finally:
    # Remove temporary test data
    delete_chunks_by_source(TEST_SOURCE)
    client.close()
