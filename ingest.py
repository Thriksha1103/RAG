import os, glob, json
import faiss
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

CHUNK_SIZE = 1000   # characters
OVERLAP = 200

def load_docs(folder="data"):
    docs = []
    for path in glob.glob(f"{folder}/*"):
        name = os.path.basename(path)
        if path.endswith(".txt"):
            with open(path, encoding="utf-8") as f:
                docs.append((name, f.read()))
        elif path.endswith(".pdf"):
            reader = PdfReader(path)
            text = "\n".join((p.extract_text() or "") for p in reader.pages)
            docs.append((name, text))
    return docs

def chunk_text(text, size=CHUNK_SIZE, overlap=OVERLAP):
    chunks, start = [], 0
    while start < len(text):
        chunks.append(text[start:start + size])
        start += size - overlap
    return chunks

if __name__ == "__main__":
    model = SentenceTransformer("all-MiniLM-L6-v2")

    records = []
    for name, text in load_docs():
        for i, c in enumerate(chunk_text(text)):
            if c.strip():
                records.append({"source": name, "chunk_id": i, "text": c})
    print("Total chunks:", len(records))

    embeddings = model.encode(
        [r["text"] for r in records],
        normalize_embeddings=True,
        show_progress_bar=True,
    ).astype("float32")

    index = faiss.IndexFlatIP(embeddings.shape[1])  # cosine similarity (normalized)
    index.add(embeddings)

    os.makedirs("store", exist_ok=True)
    faiss.write_index(index, "store/index.faiss")
    with open("store/chunks.json", "w", encoding="utf-8") as f:
        json.dump(records, f)
    print("Saved index and chunks.")