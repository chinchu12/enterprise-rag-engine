
import streamlit as st
import pymupdf

from chunker import chunk_pages
from vector_store import (
    save_chunks,
    search_chunks,
    list_indexed_documents,
    delete_chunks_by_source,
)
from pdf_rag import answer_pdf_question


# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Enterprise RAG Engine",
    page_icon="🤖",
    layout="centered"
)


# --------------------------------------------------
# 2. LOAD RAG PIPELINE
# --------------------------------------------------

@st.cache_resource
def load_rag():
    from rag_pipeline import answer_question
    return answer_question


# --------------------------------------------------
# 3. APP HEADING
# --------------------------------------------------

st.title("🤖 Enterprise RAG Intelligence Engine")

st.write(
    "Ask questions about company policies "
    "using our AI-powered knowledge assistant."
)


# --------------------------------------------------
# 4. SIDEBAR
# --------------------------------------------------

with st.sidebar:
    st.header("⚙️ RAG Architecture")

    st.write("✅ Query Rewriting")
    st.write("✅ BM25 Keyword Search")
    st.write("✅ Semantic Search")
    st.write("✅ Reciprocal Rank Fusion")
    st.write("✅ AI Reranking")
    st.write("✅ Gemma 3 Local LLM")

    st.divider()

    st.caption(
        "Built with Python, Streamlit and Ollama"
    )


# --------------------------------------------------
# 5. PDF UPLOAD + EXTRACTION + CHUNKING
# --------------------------------------------------

st.subheader("📄 Upload Company Documents")

uploaded_pdf = st.file_uploader(
    "Choose a PDF file",
    type=["pdf"]
)

if uploaded_pdf is not None:

    if uploaded_pdf.size > 10 * 1024 * 1024:
        st.error(
            "Please upload a PDF smaller than 10 MB."
        )

    else:
        try:
            # Read PDF
            with pymupdf.open(
                stream=uploaded_pdf.getvalue(),
                filetype="pdf"
            ) as pdf:

                page_texts = [
                    page.get_text("text")
                    for page in pdf
                ]

            st.success(
                f"PDF loaded! Total pages: {len(page_texts)}"
            )

            # Check extracted text
            if any(text.strip() for text in page_texts):

                # Split pages into chunks
                chunks = chunk_pages(
                    page_texts,
                    uploaded_pdf.name,
                    chunk_size=120,
                    overlap=25
                )

                st.info(
                    f"Created {len(chunks)} document chunks!"
                )

                # Save PDF chunks to Qdrant
                if chunks and st.button(
                    "📚 Index PDF in Qdrant"
                ):
                    with st.spinner(
                        "Saving document embeddings..."
                    ):
                        count = save_chunks(chunks)

                    st.success(
                        f"Successfully saved {count} "
                        "chunks to Qdrant!"
                    )

                # Preview extracted PDF page
                page_number = st.selectbox(
                    "Preview page",
                    range(1, len(page_texts) + 1)
                )

                st.text_area(
                    "Extracted text",
                    value=page_texts[
                        page_number - 1
                    ][:3000],
                    height=220,
                    disabled=True
                )

                # Preview first chunk
                if chunks:
                    with st.expander(
                        "Preview first chunk"
                    ):
                        st.write(
                            chunks[0]["text"]
                        )

                        st.caption(
                            f"Source: {chunks[0]['source']} "
                            f"| Page: {chunks[0]['page']}"
                        )

            else:
                st.warning(
                    "No readable text found. "
                    "This PDF may require OCR."
                )

        except Exception as error:
            st.error(
                f"Could not process PDF: {error}"
            )


# --------------------------------------------------
# 6. PDF SEMANTIC SEARCH
# --------------------------------------------------

st.subheader("🔎 Search Uploaded PDFs")

pdf_question = st.text_input(
    "Ask something about your indexed PDFs:",
    placeholder=(
        "How does the author approach testing?"
    ),
    key="pdf_search_question"
)

if st.button("🔍 Search PDF Chunks"):

    if not pdf_question.strip():
        st.warning(
            "Please enter a question."
        )

    else:
        with st.spinner("Searching Qdrant..."):
            try:
                results = search_chunks(
                    pdf_question,
                    top_k=3
                )

                if not results:
                    st.warning(
                        "No indexed chunks found."
                    )

                else:
                    st.success(
                        f"Found {len(results)} "
                        "matching chunks!"
                    )

                    for index, result in enumerate(
                        results,
                        start=1
                    ):
                        with st.expander(
                            f"Result {index} | "
                            f"{result['source']} | "
                            f"Page {result['page']}"
                        ):
                            st.write(
                                result["text"]
                            )

                            st.caption(
                                f"Similarity score: "
                                f"{result['score']:.3f}"
                            )

            except Exception as error:
                st.error(
                    f"Search failed: {error}"
                )


# --------------------------------------------------
# 7. AI QUESTION ANSWERING FROM UPLOADED PDFs
# --------------------------------------------------

if st.button("🤖 Ask AI About PDF"):

    if not pdf_question.strip():
        st.warning(
            "Please enter a PDF question first."
        )

    else:
        with st.spinner(
            "Gemma 3 is reading your PDF..."
        ):
            try:
                answer = answer_pdf_question(
                    pdf_question
                )

                st.subheader("🤖 AI Answer")
                st.write(answer)

            except Exception as error:
                st.error(
                    f"PDF RAG error: {error}"
                )


# --------------------------------------------------
# 8. USER QUESTION — ORIGINAL RAG PIPELINE
# --------------------------------------------------

with st.form("question_form"):

    question = st.text_input(
        "Ask your question:",
        placeholder=(
            "How many holidays do staff get?"
        )
    )

    submit = st.form_submit_button(
        "🚀 Ask AI",
        use_container_width=True
    )


# --------------------------------------------------
# 9. AI ANSWER GENERATION
# --------------------------------------------------

if submit:

    if not question.strip():
        st.warning(
            "Please enter a question."
        )

    else:
        with st.spinner(
            "Searching company knowledge..."
        ):
            try:
                answer = load_rag()(question)

                st.success(
                    "Answer generated!"
                )

                st.subheader("AI Answer")
                st.write(answer)

            except Exception as error:
                st.error(
                    f"Error: {error}"
                )


# --------------------------------------------------
# 10. DOCUMENT MANAGEMENT
# --------------------------------------------------

st.divider()

st.subheader("📁 Indexed PDF Documents")

try:
    indexed_documents = list_indexed_documents()

    if indexed_documents:

        st.success(
            f"{len(indexed_documents)} "
            "indexed document(s) found."
        )

        # Display all indexed PDFs
        for filename in indexed_documents:
            st.write(f"📄 {filename}")

        st.divider()

        # -----------------------------------------
        # DELETE PDF FEATURE
        # -----------------------------------------

        st.subheader("🗑️ Delete Indexed PDF")

        selected_pdf = st.selectbox(
            "Select a PDF to delete",
            options=indexed_documents
        )

        st.warning(
            "Deleting a PDF will remove all "
            "its indexed chunks from Qdrant."
        )

        # Require confirmation before deletion
        confirm_delete = st.checkbox(
            f"I understand that deleting "
            f"{selected_pdf} will remove "
            "its indexed chunks."
        )

        # Disable button until user confirms
        if st.button(
            "🗑️ Delete Selected PDF",
            disabled=not confirm_delete,
            type="primary"
        ):

            try:
                with st.spinner(
                    "Deleting PDF from Qdrant..."
                ):
                    delete_chunks_by_source(
                        selected_pdf
                    )

                st.rerun()

            except Exception as error:
                st.error(
                    f"Could not delete PDF: {error}"
                )

    else:
        st.info(
            "No PDF documents have been indexed yet."
        )

except Exception as error:
    st.error(
        f"Could not load indexed documents: {error}"
    )
