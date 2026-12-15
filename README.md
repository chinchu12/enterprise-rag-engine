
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



---

## PDF RAG Pipeline

The application includes a local, production-style
Retrieval-Augmented Generation (RAG) pipeline for
question answering over uploaded PDF documents.

### Features

- PDF upload and text extraction with PyMuPDF
- Overlapping text chunking with source and page metadata
- Dense embeddings using Sentence Transformers
- Persistent local vector storage with Qdrant
- Hybrid retrieval using BM25 and semantic search
- Query rewriting and Reciprocal Rank Fusion (RRF)
- Cross-encoder reranking of retrieved passages
- Grounded answer generation using Gemma 3 via Ollama
- Source references in generated answers
- Basic abstention handling for unsupported questions
- Automated evaluation with supported and unsupported questions

### Architecture

PDF Upload
    |
    v
Text Extraction + Chunking
    |
    v
Embeddings + Qdrant
    |
    v
User Question
    |
    v
Query Rewriting
    |
    v
BM25 + Semantic Retrieval
    |
    v
Reciprocal Rank Fusion
    |
    v
Cross-Encoder Reranking
    |
    v
Gemma 3 (Ollama)
    |
    v
Answer + Retrieved Sources

### Run Locally

Install dependencies:

    pip install -r requirements.txt

Install Ollama and make sure the `gemma3:4b` model
is available locally.

Start the application:

    streamlit run app.py

Upload a PDF, index its content in Qdrant, and ask
questions about the document.

### Evaluation

The project includes a starter evaluation dataset:

    evaluations/pdf_eval_cases.json

To run the automated evaluation, stop Streamlit
first to avoid simultaneous access to Qdrant Local:

    python evaluate_pdf_rag.py

Initial demonstration results:

- 3 test questions
- 3 tests passed
- 100% pass rate on this small dataset

These results demonstrate basic functionality.
They do not establish production-level accuracy,
faithfulness, security, or scalability.


---

## PDF Document Management

The application supports managing documents stored
in the local Qdrant vector database.

### Features

- View all indexed PDF documents in Streamlit
- Replace existing chunks when re-indexing a PDF
- Delete indexed PDFs using a document selector
- Require confirmation before document deletion
- Preserve other indexed documents during deletion

### Re-indexing Test

A regression test is provided in:

    check_pdf_reindex.py

To run the test, stop Streamlit first:

    python check_pdf_reindex.py

The test verifies that updating a document removes
its outdated chunks.

### Current Limitations

This is a single-user local implementation.
Document operations are based on filenames.

Production deployment would require authentication,
document ownership checks, stronger document IDs,
and safer transactional replacement of documents.
