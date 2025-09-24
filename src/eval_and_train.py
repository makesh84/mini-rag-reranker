# src/eval_and_train.py
import json
import numpy as np
from .baseline_search import BaselineSearcher
from .reranker import HybridReranker, LearnedReranker
from .utils import ensure_dirs
ensure_dirs()
s = BaselineSearcher()
with open("src/eight_questions.json","r",encoding="utf-8") as f:
    qlist = json.load(f)

# collect candidates and build training set
X = []
y = []
texts = s.texts
hybrid = HybridReranker(texts=texts)
learn = LearnedReranker()

for qobj in qlist:
    q = qobj["q"]
    expected_terms = set([t.lower() for t in qobj.get("expected_terms",[])])
    candidates = s.query(q, k=50)
    id_to_row = {m["id"]: i for i,m in enumerate(s.metas)}
    vector_scores = {}
    candidate_rows = []
    for c in candidates:
        rid = id_to_row[c["chunk_id"]]
        candidate_rows.append(rid)
        vector_scores[rid] = float(c["score"])
    vs_vals = np.array(list(vector_scores.values()), dtype=float)
    if vs_vals.max() == vs_vals.min():
        vnorm = {k: 0.0 for k in vector_scores}
    else:
        mn, mx = vs_vals.min(), vs_vals.max()
        vnorm = {k: float((v-mn)/(mx-mn)) for k,v in vector_scores.items()}
    bm25_scores = hybrid.bm25_scores(q, candidate_rows)
    vs_normed = hybrid.normalize_scores(vnorm)
    bm_normed = hybrid.normalize_scores(bm25_scores)
    for r in candidate_rows:
        v = vs_normed.get(r,0.0)
        b = bm_normed.get(r,0.0)
        title = s.metas[r]["title"].lower()
        title_hit = 1.0 if any(t in title for t in q.lower().split()) else 0.0
        query_len = len(q.split())
        chunk_len = len(s.texts[r].split())
        X.append([v,b,title_hit,query_len,chunk_len])
        # simplistic label: 1 if any expected term in chunk text
        label = 1 if any((t in s.texts[r].lower()) for t in expected_terms) else 0
        y.append(label)

X = np.array(X, dtype=float)
y = np.array(y, dtype=int)
print("Training examples:", X.shape, "Positives:", int(y.sum()))
learn.train(X,y)
print("Trained learned-reranker saved.")
