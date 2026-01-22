import os
import faiss
import pickle
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from groq import Groq

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

VECTOR_INDEX_PATH = "vectorstore/index.faiss"
CHUNKS_PATH = "vectorstore/chunks.pkl"

embed_model = SentenceTransformer("all-MiniLM-L6-v2")

def load_vectorstore():
    if not os.path.exists(VECTOR_INDEX_PATH):
        return None, None

    index = faiss.read_index(VECTOR_INDEX_PATH)
    with open(CHUNKS_PATH, "rb") as f:
        chunks = pickle.load(f)

    return index, chunks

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