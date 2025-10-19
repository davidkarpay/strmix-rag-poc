import os, numpy as np
from typing import List, Dict, Any
from .index import SimpleIndex, embed_texts

def dedupe(snips: List[Dict[str, Any]], thresh: float=0.95):
    """Remove near-duplicates by cosine of embeddings (already normalized)."""
    # light heuristic: string-level dedupe
    seen = set()
    out = []
    for s in snips:
        key = s["text"][:200]
        if key in seen: 
            continue
        seen.add(key)
        out.append(s)
    return out[:10]

def topk(index, emb_model, queries: List[str], k: int=6, all_texts=None, all_meta=None, all_ids=None):
    qv = emb_model.encode(queries, normalize_embeddings=True).astype("float32")
    D, I = index.search(qv, k)
    snips = []
    for qi, q in enumerate(queries):
        for rank, idx in enumerate(I[qi]):
            chunk_id = all_ids[idx]
            snips.append({
                "chunk_id": chunk_id,
                "text": all_texts[idx],
                "meta": all_meta[idx],
                "score": float(D[qi][rank]),
                "q": q
            })
    snips = sorted(snips, key=lambda x: (-x["score"], x["chunk_id"]))
    snips = dedupe(snips, 0.95)
    return snips
