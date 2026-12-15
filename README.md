
# Enterprise RAG Intelligence Engine

A local Retrieval-Augmented Generation (RAG) application
built with Python, Streamlit, Sentence Transformers,
BM25, and Ollama.

## Features

- Rule-based query rewriting
- BM25 keyword search
- Semantic search using sentence embeddings
- Hybrid retrieval with Reciprocal Rank Fusion (RRF)
- Cross-encoder reranking
- Retrieval evaluation using Hit@1
- Local answer generation using Gemma 3 4B
- Streamlit web interface
- Source ID references

## Architecture

User Question
    |
Query Rewriting
    |
BM25 + Semantic Search
    |
Reciprocal Rank Fusion
    |
Cross-Encoder Reranking
    |
Gemma 3 via Ollama
    |
Answer + Source Reference

## Technology Stack

- Python 3.12
- Sentence Transformers
- Rank-BM25
- Ollama (Gemma 3 4B)
- Streamlit
- Pytest

## Evaluation Results

| Retrieval Method | Hit@1 |
|---|---:|
| Basic Keyword Search | 75% |
| BM25 | 75% |
| Semantic Search | 100% |
| Hybrid Search + RRF | 100% |
| Hybrid Search + Reranking | 100% |

Evaluation uses four demonstration questions and three
sample documents. These results are not a production benchmark.

## Run Locally

1. Install Python 3.12 and Ollama.
2. Clone this repository.
3. Create and activate a virtual environment.
4. Install dependencies:

   python -m pip install -r requirements.txt

5. Ensure the `gemma3:4b` model is available in Ollama.
6. Start the application:

   python -m streamlit run app.py

## Current Limitations

- Uses three hard-coded demonstration documents.
- Query rewriting uses predefined synonym rules.
- RAG generation uses the highest-ranked document only.
- Source references are not independently verified.
- No user authentication or document-level permissions.
- Not yet configured for public production deployment.

## Future Improvements

- PDF and document ingestion
- Persistent vector database
- Larger evaluation dataset
- Retrieval quality monitoring
- Permission-aware document search
- Docker-based deployment
