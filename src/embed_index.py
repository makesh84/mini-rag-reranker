# src/embed_index.py
import numpy as np
import faiss
import os
import pickle
from sentence_transformers import SentenceTransformer
from .utils import sqlite_connect, ensure_dirs

ensure_dirs()
DB_PATH = "db/chunks.db"
EMB_DIM = 384  # all-MiniLM-L6-v2 dim
INDEX_PATH = "db/faiss.index"
EMB_STORE = "db/embeddings.npy"
META_STORE = "db/meta.pkl"
SEED = 42

def build_embeddings(batch_size=256, model_name="all-MiniLM-L6-v2"):
    model = SentenceTransformer(model_name)
    conn = sqlite_connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("SELECT id, text, title, filename FROM chunks ORDER BY id")
    rows = cur.fetchall()
    ids, texts, metas = [], [], []
    for r in rows:
        ids.append(r["id"])
        texts.append(r["text"])
        metas.append({"id": r["id"], "title": r["title"], "filename": r["filename"]})
    print(f"Encoding {len(texts)} chunks...")
    embeddings = model.encode(texts, show_progress_bar=True, convert_to_numpy=True, batch_size=batch_size)
    np.save(EMB_STORE, embeddings)
    with open(META_STORE, "wb") as f:
        pickle.dump({"ids": ids, "metas": metas, "texts": texts}, f)
    # Build FAISS
    index = faiss.IndexFlatIP(EMB_DIM)  # using inner product on normalized vectors (we will normalize)
    # normalize rows
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms[norms==0] = 1
    embeddings_norm = embeddings / norms
    index.add(embeddings_norm.astype("float32"))
    faiss.write_index(index, INDEX_PATH)
    print("FAISS index saved:", INDEX_PATH)

if __name__ == "__main__":
    build_embeddings()
