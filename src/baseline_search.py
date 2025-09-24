# src/baseline_search.py
import numpy as np
import faiss
import pickle
from sentence_transformers import SentenceTransformer
from .utils import sqlite_connect
INDEX_PATH = "db/faiss.index"
META_STORE = "db/meta.pkl"
MODEL_NAME = "all-MiniLM-L6-v2"

class BaselineSearcher:
    def __init__(self, model_name=MODEL_NAME):
        self.model = SentenceTransformer(model_name)
        self.index = faiss.read_index(INDEX_PATH)
        with open(META_STORE, "rb") as f:
            d = pickle.load(f)
        self.ids = d["ids"]
        self.metas = d["metas"]
        self.texts = d["texts"]

    def query(self, q, k=5):
        emb = self.model.encode([q], convert_to_numpy=True)
        emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12)
        D, I = self.index.search(emb.astype("float32"), k)
        # D: similarity, I: row indices
        results = []
        for score, idx in zip(D[0], I[0]):
            if idx < 0:
                continue
            results.append({
                "chunk_id": self.ids[idx],
                "score": float(score),
                "text": self.texts[idx],
                "meta": self.metas[idx]
            })
        return results

if __name__ == "__main__":
    s = BaselineSearcher()
    r = s.query("machine guarding standards", k=5)
    for x in r:
        print(x["score"], x["meta"]["title"])
