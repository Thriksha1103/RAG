import json
import faiss
import ollama
from sentence_transformers import SentenceTransformer

LLM_MODEL = "llama3.2:1b"

_embedder = SentenceTransformer("all-MiniLM-L6-v2")
_index = faiss.read_index("store/index.faiss")
with open("store/chunks.json", encoding="utf-8") as f:
    _chunks = json.load(f)


def retrieve(question, k=6):
    qv = _embedder.encode([question], normalize_embeddings=True).astype("float32")
    scores, ids = _index.search(qv, k)
    return [
        {**_chunks[i], "score": float(s)}
        for s, i in zip(scores[0], ids[0]) if i != -1
    ]


def answer(question, k=6):
    hits = retrieve(question, k)
    context = "\n\n".join(f"[Source: {h['source']}]\n{h['text']}" for h in hits)
    prompt = f"""You are a helpful assistant. Answer the question using ONLY the context below.
If the answer is not in the context, say "I could not find this in the documents."

Context:
{context}

Question: {question}

Answer:"""
    resp = ollama.chat(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0},
    )
    return resp["message"]["content"], hits


if __name__ == "__main__":
    ans, hits = answer("When did Chandrayaan-3 land on the Moon?")
    print(ans)
    print([h["source"] for h in hits])