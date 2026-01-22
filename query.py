import os
import faiss
import pickle
import streamlit as st
from sentence_transformers import SentenceTransformer
from groq import Groq

# ---------------- API KEY (CLOUD + LOCAL SAFE) ----------------
api_key = None

# Prefer Streamlit secrets (Streamlit Cloud)
if "GROQ_API_KEY" in st.secrets:
    api_key = st.secrets["GROQ_API_KEY"]
else:
    # Fallback for local environment
    api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise RuntimeError("GROQ_API_KEY not found. Please set it in Streamlit secrets or environment variables.")

client = Groq(api_key=api_key)

# ---------------- VECTOR STORE PATHS ----------------
VECTOR_INDEX_PATH = "vectorstore/index.faiss"
CHUNKS_PATH = "vectorstore/chunks.pkl"

# ---------------- EMBEDDING MODEL ----------------
embed_model = SentenceTransformer("all-MiniLM-L6-v2")

# ---------------- LOAD VECTOR STORE ----------------
def load_vectorstore():
    if not os.path.exists(VECTOR_INDEX_PATH):
        return None, None

    index = faiss.read_index(VECTOR_INDEX_PATH)
    with open(CHUNKS_PATH, "rb") as f:
        chunks = pickle.load(f)

    return index, chunks

# ---------------- ASK QUESTION ----------------
def ask_question(question, top_k=3):
    index, chunks = load_vectorstore()
    if index is None:
        return "❌ Please upload and process a PDF first."

    q_embedding = embed_model.encode([question])
    _, indices = index.search(q_embedding, top_k)

    context = "\n".join([chunks[i] for i in indices[0]])

    prompt = f"""
You are DocuMind, a document-based AI assistant.
Answer ONLY using the context below.
If the answer is not present, say "I don't know".

Context:
{context}

Question:
{question}
"""

    completion = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2
    )

    return completion.choices[0].message.content