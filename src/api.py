# src/api.py
from fastapi import FastAPI
from pydantic import BaseModel
from .baseline_search import BaselineSearcher
from .reranker import HybridReranker, LearnedReranker
from .utils import sqlite_connect, ensure_dirs, load_sources
import numpy as np
import sqlite3
import json

ensure_dirs()
app = FastAPI(title="Mini RAG + Reranker Q&A")

# load resources
searcher = BaselineSearcher()
# metadata loaded inside baseline_searcher: texts, ids, metas
with open("db/meta.pkl","rb") as f:
    import pickle
    meta = pickle.load(f)
texts = meta["texts"]

hybrid = HybridReranker(texts=texts)
learned = LearnedReranker()

DB_CONN = sqlite_connect()
SOURCES = load_sources("data/sources.json")

ABSTAIN_THRESHOLD = 0.25  # below this final_score we abstain

class AskReq(BaseModel):
    q: str
    k: int = 5
    mode: str = "hybrid"  # "baseline" | "hybrid" | "learned"

@app.post("/ask")
def ask(req: AskReq):
    q = req.q
    k = req.k
    mode = req.mode
    # 1) baseline candidates: top-30 by vector (k expanded to candidates)
    candidate_k = max(50, k*10)
    baseline_candidates = searcher.query(q, k=candidate_k)
    if not baseline_candidates:
        return {"answer": None, "contexts": [], "reranker_used": None}
    # map row idx (in meta) -> vector score
    # We need meta.index for mapping: baseline returns chunk_id; find its row index
    id_to_row = {m["id"]: i for i,m in enumerate(searcher.metas)}
    vector_scores = {}
    candidate_rows = []
    for c in baseline_candidates:
        cid = c["chunk_id"]
        row = id_to_row[cid]
        candidate_rows.append(row)
        vector_scores[row] = float(c["score"])
    # 2) compute BM25 for these candidates
    bm25_scores = hybrid.bm25_scores(q, candidate_rows)
    # 3) normalize vector to 0-1 per query
    vs_vals = np.array(list(vector_scores.values()), dtype=float)
    if vs_vals.max() == vs_vals.min():
        vnorm = {k: 0.0 for k in vector_scores}
    else:
        mn, mx = vs_vals.min(), vs_vals.max()
        vnorm = {k: float((v - mn)/(mx - mn)) for k, v in vector_scores.items()}
    # 4) rerank based on mode
    if mode == "baseline":
        # just return top-k baseline
        sorted_rows = sorted(vector_scores.items(), key=lambda x: x[1], reverse=True)[:k]
        contexts = []
        for row, score in sorted_rows:
            contexts.append({
                "chunk_id": searcher.ids[row],
                "score": float(score),
                "text": searcher.texts[row],
                "meta": searcher.metas[row]
            })
        # extractive answer = top chunk first 400 chars (simple)
        top = contexts[0] if contexts else None
        if not top or top["score"] < ABSTAIN_THRESHOLD:
            return {"answer": None, "contexts": contexts, "reranker_used": "baseline"}
        ans = top["text"].strip()[:800]
        citation = {"title": top["meta"]["title"], "url": top["meta"].get("doc_id") or top["meta"].get("filename")}
        return {"answer": ans, "citation": citation, "contexts": contexts, "reranker_used": "baseline"}
    elif mode == "hybrid":
        blended = hybrid.blend(vnorm, bm25_scores, alpha=0.6)
        sorted_items = sorted(blended.items(), key=lambda x: x[1], reverse=True)[:k]
        contexts = []
        for row, score in sorted_items:
            contexts.append({
                "chunk_id": searcher.ids[row],
                "score": float(score),
                "vector_score": float(vnorm.get(row, 0.0)),
                "bm25_score": float(bm25_scores.get(row, 0.0)),
                "text": searcher.texts[row],
                "meta": searcher.metas[row]
            })
        top = contexts[0] if contexts else None
        if not top or top["score"] < ABSTAIN_THRESHOLD:
            return {"answer": None, "contexts": contexts, "reranker_used": "hybrid"}
        ans = top["text"].strip()[:800]
        citation = {"title": top["meta"]["title"], "url": top["meta"].get("doc_id") or top["meta"].get("filename")}
        return {"answer": ans, "citation": citation, "contexts": contexts, "reranker_used": "hybrid"}
    elif mode == "learned":
        # features: vector_score_norm, bm25_norm, title_hit(0/1), query_len, chunk_len
        # compute per-candidate features
        vs_normed = hybrid.normalize_scores(vnorm)
        bm25_normed = hybrid.normalize_scores(bm25_scores)
        X = []
        rows = []
        qtok = set(q.lower().split())
        for row in candidate_rows:
            rows.append(row)
            v = vs_normed.get(row, 0.0)
            b = bm25_normed.get(row, 0.0)
            title = searcher.metas[row]["title"].lower()
            title_hit = 1.0 if any(t in title for t in qtok) else 0.0
            query_len = len(q.split())
            chunk_len = len(searcher.texts[row].split())
            X.append([v, b, title_hit, query_len, chunk_len])
        import numpy as np
        X = np.array(X, dtype=float)
        if learned.clf is None:
            # fallback to hybrid if no model
            return {"answer": None, "contexts": [], "reranker_used": "learned (no model)"}
        probs = learned.score(X)
        # map rows->prob
        row_probs = {r: float(p) for r,p in zip(rows, probs)}
        sorted_items = sorted(row_probs.items(), key=lambda x: x[1], reverse=True)[:k]
        contexts = []
        for row, score in sorted_items:
            contexts.append({
                "chunk_id": searcher.ids[row],
                "score": float(score),
                "vector_score": float(vnorm.get(row, 0.0)),
                "bm25_score": float(bm25_scores.get(row, 0.0)),
                "text": searcher.texts[row],
                "meta": searcher.metas[row]
            })
        top = contexts[0] if contexts else None
        if not top or top["score"] < ABSTAIN_THRESHOLD:
            return {"answer": None, "contexts": contexts, "reranker_used": "learned"}
        ans = top["text"].strip()[:800]
        citation = {"title": top["meta"]["title"], "url": top["meta"].get("doc_id") or top["meta"].get("filename")}
        return {"answer": ans, "citation": citation, "contexts": contexts, "reranker_used": "learned"}
    else:
        return {"error": "unknown mode"}
