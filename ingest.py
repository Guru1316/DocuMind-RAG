from PyPDF2 import PdfReader
from sentence_transformers import SentenceTransformer
import faiss
import pickle
import os

model = SentenceTransformer("all-MiniLM-L6-v2")

def load_pdf(pdf_path):
    reader = PdfReader(pdf_path)
    text = ""
    for page in reader.pages:
        text += page.extract_text()
    return text

def chunk_text(text, chunk_size=500):
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size):
        chunks.append(" ".join(words[i:i + chunk_size]))
    return chunks

def ingest_pdf(pdf_path):
    text = load_pdf(pdf_path)
    chunks = chunk_text(text)

    embeddings = model.encode(chunks)

    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)

    os.makedirs("vectorstore", exist_ok=True)

    faiss.write_index(index, "vectorstore/index.faiss")
    with open("vectorstore/chunks.pkl", "wb") as f:
        pickle.dump(chunks, f)

    return "PDF successfully processed!"