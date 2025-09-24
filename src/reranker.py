# src/reranker.py
import numpy as np
from rank_bm25 import BM25Okapi
import pickle, os, json
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import MinMaxScaler
from sentence_transformers import SentenceTransformer
from .utils import sqlite_connect

MODEL_PATH = "models/learned_reranker.pkl"

class HybridReranker:
    def __init__(self, texts):
        # texts: list of chunk texts (order must match embeddings meta)
        self.tokenized = [t.lower().split() for t in texts]
        self.bm25 = BM25Okapi(self.tokenized)

    def bm25_scores(self, query, candidates_idx):
        qtok = query.lower().split()
        scores = self.bm25.get_scores(qtok)
        # return per-candidate scores
        return {idx: float(scores[idx]) for idx in candidates_idx}

    @staticmethod
    def normalize_scores(scores):
        # scores: dict idx->score; normalize to 0-1 per query
        vals = np.array(list(scores.values()), dtype=float)
        if vals.max() == vals.min():
            return {k: 0.0 for k in scores}
        mn, mx = vals.min(), vals.max()
        return {k: float((v - mn) / (mx - mn)) for k, v in scores.items()}

    def blend(self, vector_scores, bm25_scores, alpha=0.6):
        # vector_scores & bm25_scores are dicts idx->score (vector_score already in 0-1)
        vs_n = self.normalize_scores(vector_scores)
        ks_n = self.normalize_scores(bm25_scores)
        final = {}
        for k in set(list(vs_n.keys()) + list(ks_n.keys())):
            v = vs_n.get(k, 0.0)
            b = ks_n.get(k, 0.0)
            final[k] = alpha * v + (1 - alpha) * b
        return final

class LearnedReranker:
    def __init__(self, model_path=MODEL_PATH):
        self.model_path = model_path
        if os.path.exists(model_path):
            with open(model_path, "rb") as f:
                self.clf, self.scaler = pickle.load(f)
        else:
            self.clf = None
            self.scaler = None

    def train(self, X, y):
        # X: n x f numeric; y: labels
        scaler = MinMaxScaler()
        Xs = scaler.fit_transform(X)
        clf = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
        clf.fit(Xs, y)
        with open(self.model_path, "wb") as f:
            pickle.dump((clf, scaler), f)
        self.clf = clf
        self.scaler = scaler

    def score(self, X):
        Xs = self.scaler.transform(X)
        probs = self.clf.predict_proba(Xs)[:, 1]
        return probs
