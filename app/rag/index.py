import os, json, hashlib, time
import numpy as np

try:
    import faiss  # optional
    HAVE_FAISS = True
except Exception:
    faiss = None
    HAVE_FAISS = False

from sentence_transformers import SentenceTransformer

def stable_id(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:12]

class SimpleIndex:
    """
    Wraps FAISS if available, else falls back to NumPy cosine search.
    """
    def __init__(self, dim: int):
        self.dim = dim
        self.vecs = None
        self.meta = []
        self.ids = []
        self.faiss_index = None

    def add(self, vectors: np.ndarray, metas: list, ids: list):
        if self.vecs is None:
            self.vecs = vectors.astype("float32")
        else:
            self.vecs = np.vstack([self.vecs, vectors.astype("float32")])
        self.meta.extend(metas)
        self.ids.extend(ids)

        if HAVE_FAISS:
            if self.faiss_index is None:
                self.faiss_index = faiss.IndexFlatIP(self.dim)
            self.faiss_index.add(vectors.astype("float32"))

    def search(self, query_vecs: np.ndarray, k: int=6):
        if HAVE_FAISS and self.faiss_index is not None:
            D, I = self.faiss_index.search(query_vecs.astype("float32"), k)
            return D, I
        # fallback cosine
        # normalize
        A = self.vecs
        q = query_vecs
        A_norm = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-9)
        q_norm = q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-9)
        sims = np.dot(q_norm, A_norm.T)  # [nq, nA]
        # topk
        I = np.argsort(-sims, axis=1)[:, :k]
        D = np.take_along_axis(sims, I, axis=1)
        return D, I

def embed_texts(model, texts):
    return model.encode(texts, normalize_embeddings=True)

def save_index(path, vecs, meta, ids, dim):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path, vecs=vecs, meta=np.array(meta, dtype=object), ids=np.array(ids, dtype=object), dim=np.array([dim]))
    return path

def load_index(path):
    z = np.load(path, allow_pickle=True)
    vecs = z["vecs"]
    meta = list(z["meta"])
    ids = list(z["ids"])
    dim = int(z["dim"][0])
    idx = SimpleIndex(dim)
    idx.add(vecs, meta, ids)
    return idx, meta, ids

def chunk_text(text: str, page: int, step: int=1000, overlap: int=200):
    chunks = []
    n = max(1, len(text) - step)
    start = 0
    while start <= n:
        chunk = text[start:start+step]
        chunks.append({"text": chunk, "meta": {"page": page}})
        start += max(1, step - overlap)
    return chunks

def now_id(prefix="case"):
    return f"{prefix}-{int(time.time())}"
