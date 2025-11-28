# src/inference/recommend.py
from .load_models import load_vector_store
import numpy as np
import faiss

# lazy load
_index, _meta, _embedder = None, None, None

def _ensure_loaded():
    global _index, _meta, _embedder
    if _index is None:
        _index, _meta, _embedder = load_vector_store()

def recommend_tips(task: str, top_k: int = 5):
    global _index, _meta, _embedder
    _ensure_loaded()

    # Embed the task
    emb = _embedder.encode([task])

    # Get FAISS results
    scores, ids = _index.search(emb, top_k)

    results = []
    used_ids = set()  # prevent duplicates

    for idx, score in zip(ids[0], scores[0]):
        # Skip FAISS padding indexes
        if idx < 0 or idx >= len(_meta):
            continue

        # Skip duplicate results
        if idx in used_ids:
            continue
        used_ids.add(idx)

        # Skip extremely low FAISS scores (padding)
        if score < -1e20:
            continue

        results.append({
            "id": int(idx),
            "text": str(_meta[idx]),
            "score": float(score)
        })

    # If results less than top_k, that's fine—just return whatever exists
    return results

