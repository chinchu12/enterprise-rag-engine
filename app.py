
import streamlit as st

# Configure the page
st.set_page_config(
    page_title="Enterprise RAG Engine",
    page_icon="🤖",
    layout="centered"
)


# Load our existing RAG pipeline
@st.cache_resource
def load_rag():
    from rag_pipeline import answer_question
    return answer_question


# App heading
st.title("🤖 Enterprise RAG Intelligence Engine")

st.write(
    "Ask questions about company policies "
    "using our AI-powered knowledge assistant."
)

# Sidebar
with st.sidebar:
    st.header("⚙️ RAG Architecture")

    st.write("✅ Query Rewriting")
    st.write("✅ BM25 Keyword Search")
    st.write("✅ Semantic Search")
    st.write("✅ Reciprocal Rank Fusion")
    st.write("✅ AI Reranking")
    st.write("✅ Gemma 3 Local LLM")

    st.divider()
    st.caption("Built with Python, Streamlit and Ollama")


# User question
with st.form("question_form"):
    question = st.text_input(
        "Ask your question:",
        placeholder="How many holidays do staff get?"
    )

    submit = st.form_submit_button(
        "🚀 Ask AI",
        use_container_width=True
    )


# Generate answer
if submit:
    if not question.strip():
        st.warning("Please enter a question.")

    else:
        with st.spinner("Searching company knowledge..."):
            try:
                answer = load_rag()(question)

                st.success("Answer generated!")
                st.subheader("AI Answer")
                st.write(answer)

            except Exception as error:
                st.error(f"Error: {error}")
