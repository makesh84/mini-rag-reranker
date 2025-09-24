# src/ingest.py
import pdfplumber
import json
import os
import math
from tqdm import tqdm
from .utils import normalize_text, load_sources, sqlite_connect, ensure_dirs

ensure_dirs()

# Config
DB_PATH = "db/chunks.db"
CHUNK_MIN = 100  # min chars per chunk
CHUNK_MAX = 2000 # max chars; we will split by paragraphs into ~200-400 words

def create_schema(conn):
    cur = conn.cursor()
    cur.execute("""
    CREATE TABLE IF NOT EXISTS chunks (
        id INTEGER PRIMARY KEY,
        doc_id TEXT,
        title TEXT,
        filename TEXT,
        chunk_index INTEGER,
        text TEXT,
        tokens INTEGER
    )
    """)
    cur.execute("CREATE INDEX IF NOT EXISTS idx_doc ON chunks(doc_id)")
    conn.commit()

def paragraph_chunker(text, max_chars=1500):
    # Break text into paragraph-like chunks
    paras = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks = []
    cur = ""
    for p in paras:
        if not cur:
            cur = p
        elif len(cur) + 1 + len(p) <= max_chars:
            cur = cur + "\n\n" + p
        else:
            chunks.append(cur)
            cur = p
    if cur:
        chunks.append(cur)
    return chunks
def ingest_pdfs(
    zip_path="/home/makesh/mini-rag-reranker/data/industrial-safety-pdfs.zip",
    sources_path="/home/makesh/mini-rag-reranker/data/sources.json"
):
    import zipfile, io
    conn = sqlite_connect(DB_PATH)
    create_schema(conn)
    sources = load_sources(sources_path)
    # sources should map filename -> {title, url}

    skipped, processed = 0, 0

    with zipfile.ZipFile(zip_path, "r") as z:
        names = [n for n in z.namelist() if n.lower().endswith(".pdf")]
        for fname in tqdm(names, desc="PDFs"):
            with z.open(fname) as fp:
                b = fp.read()

            try:
                with pdfplumber.open(io.BytesIO(b)) as pdf:
                    full_text = []
                    for i, p in enumerate(pdf.pages):
                        try:
                            text = p.extract_text() or ""
                            if text.strip():
                                full_text.append(text)
                        except Exception as e:
                            print(f"[WARN] Skipping page {i} of {fname}: {e}")
                            continue
            except Exception as e:
                print(f"[WARN] Skipping {fname}: not a valid PDF ({e})")
                skipped += 1
                continue  # skip this file


            full_text = "\n\n".join(full_text)
            full_text = normalize_text(full_text)
            chunks = paragraph_chunker(full_text, max_chars=1500)
            meta = sources.get(os.path.basename(fname), {})

            cur = conn.cursor()
            for i, c in enumerate(chunks):
                if len(c) < CHUNK_MIN:
                    continue
                cur.execute(
                    """
                    INSERT INTO chunks (doc_id, title, filename, chunk_index, text, tokens)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        meta.get("url", ""),
                        meta.get("title", os.path.basename(fname)),
                        os.path.basename(fname),
                        i,
                        c,
                        len(c.split()),
                    ),
                )
            conn.commit()
            processed += 1

    print(f"Ingest complete. DB: {DB_PATH} — {processed} PDFs processed, {skipped} skipped")

if __name__ == "__main__":
    ingest_pdfs()
