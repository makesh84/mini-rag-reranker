# mini-rag-reranker

## What this project does
- Ingests a zip of 20 public PDFs (industrial & machine safety).
- Splits documents into paragraph-sized chunks and stores them in SQLite.
- Encodes chunks with `sentence-transformers` (all-MiniLM-L6-v2), builds FAISS index.
- Provides baseline vector similarity search (cosine / FAISS).
- Implements two rerankers:
  - **Hybrid**: blends normalized vector score with BM25 lexical score (α = 0.6).
  - **Learned**: tiny logistic regression trained on features (vector, bm25, title_hit, query_len, chunk_len).
- Serves `POST /ask` that returns a short extractive answer (or abstains) plus contexts (chunks with scores and citation).

## Setup (CPU only)
1. Create a Python venv and install:
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
2. Place provided artifacts in data/:
   (i) data/industrial-safety-pdfs.zip
   (ii) data/sources.json (mapping filename → {title, url})

3. Run ingestion:
   python src/ingest.py
   
4. Build embeddings and index:
   python src/embed_index.py

5. (Optional) Train tiny learned reranker using your 8 Qs file:
   python src/eval_and_train.py

6. Run API:
   uvicorn src.api:app --host 0.0.0.0 --port 8000
