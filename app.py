import streamlit as st
from ingest import ingest_pdf
from query import ask_question
import os

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="DocuMind-RAG",
    page_icon="📄",
    layout="centered"
)

# ---------------- SESSION STATE ----------------
if "pdf_processed" not in st.session_state:
    st.session_state.pdf_processed = False

if "question" not in st.session_state:
    st.session_state.question = ""

if "answer" not in st.session_state:
    st.session_state.answer = ""

# ---------------- RESET FUNCTION ----------------
def reset_app():
    st.session_state.pdf_processed = False
    st.session_state.question = ""
    st.session_state.answer = ""

    if os.path.exists("vectorstore/index.faiss"):
        os.remove("vectorstore/index.faiss")

    if os.path.exists("vectorstore/chunks.pkl"):
        os.remove("vectorstore/chunks.pkl")

    if os.path.exists("data/uploaded.pdf"):
        os.remove("data/uploaded.pdf")

# ---------------- SIDEBAR ----------------
with st.sidebar:
    st.title("📄 DocuMind-RAG")
    st.caption("AI-powered PDF Question Answering using RAG")

    st.markdown("---")

    uploaded_file = st.file_uploader(
        "Upload a PDF",
        type="pdf",
        disabled=st.session_state.pdf_processed,
        help="Only one PDF can be processed at a time"
    )

    if uploaded_file and not st.session_state.pdf_processed:
        os.makedirs("data", exist_ok=True)
        pdf_path = "data/uploaded.pdf"

        with open(pdf_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        if st.button("🚀 Process PDF", use_container_width=True):
            with st.spinner("Processing PDF..."):
                msg = ingest_pdf(pdf_path)

            st.session_state.pdf_processed = True
            st.session_state.question = ""
            st.session_state.answer = ""

            st.success(msg)
            st.rerun()

    st.markdown("---")

    if st.session_state.pdf_processed:
        st.success("✅ PDF Ready for Q&A")

        if st.button("🗑️ Clear & Reset", use_container_width=True):
            reset_app()
            st.success("App reset. Upload a new PDF.")
            st.rerun()
    else:
        st.info("📌 Upload and process a PDF to begin")

# ---------------- MAIN CONTENT ----------------
st.markdown("## Ask Questions from your PDF")

st.text_input(
    "Type your question here",
    placeholder="e.g. Explain SDG 9 in simple terms",
    disabled=not st.session_state.pdf_processed,
    key="question"
)

# ---------------- ANSWERING ----------------
if st.session_state.question and st.session_state.pdf_processed:
    with st.spinner("🧠 DocuMind is thinking..."):
        st.session_state.answer = ask_question(st.session_state.question)

# ---------------- ANSWER ----------------
if st.session_state.answer:
    st.markdown("### 📌 Answer")
    st.markdown(
        f"""
        <div style="
            background-color:#111827;
            padding:20px;
            border-radius:12px;
            border:1px solid #1f2937;
            font-size:16px;
            line-height:1.6;
        ">
        {st.session_state.answer}
        </div>
        """,
        unsafe_allow_html=True
    )

# ---------------- FOOTER ----------------
st.markdown("---")
st.caption("⚡ Built with FAISS + Groq + Streamlit | DocuMind-RAG")