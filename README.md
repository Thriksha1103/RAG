# Document Q&A Assistant using RAG

A fully local Retrieval-Augmented Generation (RAG) system that answers questions from a set of documents and shows the source of each answer. Built with open-source tools only, no paid APIs.

**Domain:** ISRO (8 Wikipedia articles: ISRO, Chandrayaan-3, Mars Orbiter Mission, Aditya-L1, Gaganyaan, PSLV, GSLV, Vikram Sarabhai)

## How it works

```
Documents -> Chunks (1000 chars, 200 overlap) -> Embeddings (all-MiniLM-L6-v2)
          -> FAISS index -> Top-k retrieval -> Prompt -> Llama 3.2 (Ollama) -> Answer + Sources
```

## Tech stack

| Layer | Tool |
|---|---|
| Document loading | pypdf, plain text files |
| Chunking | Custom character splitter (1000 / 200 overlap) |
| Embeddings | sentence-transformers `all-MiniLM-L6-v2` |
| Vector store | FAISS (local) |
| Local LLM | Ollama, Llama 3.2 |
| Demo app | Streamlit |

## Project structure

```
rag-project/
├── data/               documents (.txt)
├── store/              FAISS index + chunks (created by ingest.py)
├── download_docs.py    downloads the Wikipedia articles
├── ingest.py           chunk + embed + build FAISS index
├── rag.py              retrieval + answer generation
├── app.py              Streamlit chat app
├── evaluate.py         runs the test set
├── test_set.json       test questions with expected answers
└── requirements.txt
```

## Setup

1. Install Python 3.10 to 3.12 and [Ollama](https://ollama.com).
2. Pull the model:
   ```bash
   ollama pull llama3.2
   ```
3. Create a virtual environment and install packages:
   ```bash
   python -m venv venv
   venv\Scripts\activate        # Windows
   pip install -r requirements.txt
   ```

## Run

```bash
python download_docs.py     # download documents into data/
python ingest.py            # build the vector index (run once)
python rag.py               # quick test
streamlit run app.py        # chat app at http://localhost:8501
python evaluate.py          # evaluate on test_set.json
```

## Evaluation

Test set: 12 questions with expected answers and source files (`test_set.json`).

| Chunk size / overlap | Top-k | Retrieval accuracy | Answer accuracy |
|---|---|---|---|
| 1000 / 200 | 6 | 12/12 (100%) | 10/12 (83%) |

## Screenshots



## Limitations and future work

- A small local model can miss details or hallucinate.
- Possible improvements: re-ranking, hybrid (keyword + vector) search, better PDF table handling.