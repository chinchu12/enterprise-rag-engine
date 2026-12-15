
import re

from rank_bm25 import BM25Okapi
from retriever import DOCUMENTS


# Step 1: Convert text into individual words
def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


# Step 2: Get our documents
doc_ids = list(DOCUMENTS.keys())
doc_texts = list(DOCUMENTS.values())


# Step 3: Tokenize every document
tokenized_docs = [
    tokenize(text) for text in doc_texts
]


# Step 4: Create the BM25 search index
bm25 = BM25Okapi(tokenized_docs)


# Step 5: Search documents using BM25
def search_bm25(query, top_k=3):

    query_tokens = tokenize(query)

    if not query_tokens:
        return []

    scores = bm25.get_scores(query_tokens)

    ranked = sorted(
        zip(doc_ids, scores),
        key=lambda item: (-item[1], item[0])
    )

    return [
        (doc_id, round(float(score), 3))
        for doc_id, score in ranked[:top_k]
        if score > 0
    ]


# Step 6: Try different questions
if __name__ == "__main__":

    questions = [
        "password",
        "annual leave",
        "P1",
        "How many holidays do staff get?"
    ]

    for question in questions:
        print("\nQuestion:", question)
        print("BM25 results:", search_bm25(question))
