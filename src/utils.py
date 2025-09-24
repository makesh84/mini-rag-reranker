# src/utils.py
import json, os, re, sqlite3
from typing import Dict, Any

def load_sources(path="data/sources.json"):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    # If it's a list, convert to dict keyed by filename
    if isinstance(data, list):
        # expect each item to have "filename", "title", "url"
        return {
            os.path.basename(item["filename"]): {
                "title": item.get("title", os.path.basename(item["filename"])),
                "url": item.get("url", "")
            }
            for item in data
            if "filename" in item
        }
    elif isinstance(data, dict):
        return data
    else:
        raise ValueError("Unsupported sources.json format")

def normalize_text(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()

def ensure_dirs():
    os.makedirs("db", exist_ok=True)
    os.makedirs("models", exist_ok=True)
    os.makedirs("data", exist_ok=True)

def sqlite_connect(db_path="db/chunks.db"):
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn
